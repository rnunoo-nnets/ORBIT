"""Point-in-time feature construction for existing-branch and new-branch forecast tasks.

Timing rules (documented in docs/methodology.md):
  * Origin year T = SOD reference date June 30 of T.
  * LODES features use year T-3 (LODES is published with a ~2-3 year lag).
  * Competition features use SOD year T (existing-branch task) or Y-1 (new branch opening in Y).
  * ACS and OSM are NOT used in historical training (no point-in-time table-based ACS before 2021 vintage).
  * Labels: log1p(deposits_k) at T+h, h=1..5. Zero-deposit rows and booking-office outliers are masked.
"""
import sys
from pathlib import Path
import numpy as np
import polars as pl
import h3

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines"))
from config import PROCESSED, SEED  # noqa: E402

LODES_LAG = 3
HORIZONS = [1, 2, 3, 4, 5]
TRAIN_LABEL_CUTOFF = 2021  # labels in years <= cutoff used for training; later years are out-of-time test
LODES_VARS = ["rac_jobs", "wac_jobs", "rac_earn_high", "rac_earn_low", "wac_finance", "wac_retail", "wac_professional", "wac_accom_food"]
RINGS = [0, 1, 2, 3, 5]
CBD = (41.8819, -87.6278)


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def load():
    d = {n: pl.read_parquet(PROCESSED / f"{n}.parquet") for n in ["cells", "cell_lodes_year", "branches", "branch_ring_year"]}
    return d


def lodes_ring_features(cells_needed: pl.DataFrame, lodes: pl.DataFrame) -> pl.DataFrame:
    """cells_needed: columns h3, lodes_year. Returns log1p k-ring sums of LODES variables (k in RINGS)."""
    u = cells_needed.unique()
    rec_h, rec_n, rec_k = [], [], []
    for c in u["h3"].unique().to_list():
        for k in range(0, max(RINGS) + 1):
            for n in (h3.grid_ring(c, k) if k else [c]):
                rec_h.append(c); rec_n.append(n); rec_k.append(k)
    disk = pl.DataFrame({"h3": rec_h, "nb": rec_n, "k": rec_k})
    x = u.join(disk, on="h3").join(lodes.select(["h3", "lodes_year"] + LODES_VARS).rename({"h3": "nb"}), on=["nb", "lodes_year"], how="left").fill_null(0)
    out = u
    for K in RINGS:
        agg = x.filter(pl.col("k") <= K).group_by(["h3", "lodes_year"]).agg([pl.col(v).sum().log1p().alias(f"{v}_k{K}") for v in LODES_VARS])
        out = out.join(agg, on=["h3", "lodes_year"], how="left")
    return out.fill_null(0)


def own_bank_counts(br: pl.DataFrame) -> pl.DataFrame:
    """Own-bank branches within k<=5 of each (year, branch) excluding itself."""
    rec = []
    for y, h, cert in zip(br["year"], br["h3"], br["cert"]):
        for n in h3.grid_disk(h, 5):
            rec.append((y, n, cert))
    d = pl.DataFrame(rec, schema=["year", "h3", "cert"], orient="row").group_by(["year", "h3", "cert"]).len("own_k5")
    return d


def bank_year(br):
    return br.group_by(["year", "cert"]).agg(pl.col("deposits_k").sum().log1p().alias("bank_mkt_dep_log"),
                                              pl.len().alias("bank_mkt_branches"),
                                              pl.col("bank_assets_k").max().log1p().alias("bank_assets_log"))


def comp_features(rings, year_col="comp_year"):
    cols = []
    for k in RINGS:
        cols += [f"br_k{k}", f"dep_k{k}", f"banks_k{k}"]
    return rings.select(["h3", "year"] + cols).rename({"year": year_col})


def build_existing(d):
    br = d["branches"].filter(pl.col("in_study_cells"))
    label_ok = ~pl.col("flag_zero_deposits") & ~pl.col("flag_booking_outlier")
    obs = br.select("branch_id", "year", pl.when(label_ok).then(pl.col("deposits_k").log1p()).otherwise(None).alias("y"))
    base = br.filter(label_ok & (pl.col("year") >= 2015)).select(
        "branch_id", "year", "cert", "h3", "lat", "lon", "service_type", "is_main_office", "established", "deposits_k", "county_fips")
    base = base.rename({"year": "origin"})
    # history known at origin
    for lag in (1, 2):
        base = base.join(obs.rename({"year": "yy", "y": f"dep_lag{lag}"}).with_columns((pl.col("yy") + lag).alias("origin")).drop("yy"),
                         on=["branch_id", "origin"], how="left")
    base = base.with_columns(pl.col("deposits_k").log1p().alias("dep_log_t"),
                             (pl.col("origin") - pl.col("established").dt.year()).clip(0, 150).fill_null(30).alias("age"))
    base = base.with_columns((pl.col("dep_log_t") - pl.col("dep_lag1")).alias("growth_1"), (pl.col("dep_log_t") - pl.col("dep_lag2")).alias("growth_2"))
    # labels
    for h in HORIZONS:
        base = base.join(obs.rename({"year": "yy", "y": f"y_h{h}"}).with_columns((pl.col("yy") - h).alias("origin")).drop("yy"),
                         on=["branch_id", "origin"], how="left")
    base = base.with_columns((pl.col("origin") - LODES_LAG).alias("lodes_year"), pl.col("origin").alias("comp_year"))
    return base


def build_new(d):
    br = d["branches"].filter(pl.col("in_study_cells"))
    label_ok = ~pl.col("flag_zero_deposits") & ~pl.col("flag_booking_outlier")
    obs = br.select("branch_id", "year", pl.when(label_ok).then(pl.col("deposits_k").log1p()).otherwise(None).alias("y"))
    opens = br.filter(pl.col("de_novo_in_window") & (pl.col("year") == pl.col("first_year"))).select(
        "branch_id", pl.col("year").alias("open_year"), "cert", "h3", "lat", "lon", "service_type", "is_main_office", "county_fips")
    for a in HORIZONS:  # age a: first SOD observation is age 1
        opens = opens.join(obs.rename({"year": "yy", "y": f"y_h{a}"}).with_columns((pl.col("yy") - a + 1).alias("open_year")).drop("yy"),
                           on=["branch_id", "open_year"], how="left")
    # features strictly before opening: SOD year Y-1 competition and bank presence, LODES Y-1-3
    opens = opens.with_columns((pl.col("open_year") - 1).alias("origin"))
    opens = opens.with_columns((pl.col("origin") - LODES_LAG).alias("lodes_year"), pl.col("origin").alias("comp_year"))
    return opens


def attach_common(df, d, existing: bool):
    lodes = d["cell_lodes_year"]
    lf = lodes_ring_features(df.select("h3", "lodes_year"), lodes)
    df = df.join(lf, on=["h3", "lodes_year"], how="left")
    comp = comp_features(d["branch_ring_year"])
    df = df.join(comp, on=["h3", "comp_year"], how="left").fill_null(strategy="zero") if False else df.join(comp, on=["h3", "comp_year"], how="left")
    for k in RINGS:
        df = df.with_columns(pl.col(f"br_k{k}").fill_null(0), pl.col(f"dep_k{k}").fill_null(0), pl.col(f"banks_k{k}").fill_null(0))
        if existing:  # remove the branch itself from competition counts
            df = df.with_columns((pl.col(f"br_k{k}") - 1).clip(0), (pl.col(f"dep_k{k}") - pl.col("deposits_k")).clip(0))
        df = df.with_columns(pl.col(f"dep_k{k}").log1p())
    br = d["branches"].filter(pl.col("in_study_cells"))
    own = own_bank_counts(br.select("year", "h3", "cert"))
    df = df.join(own.rename({"year": "comp_year"}), on=["comp_year", "h3", "cert"], how="left").with_columns(pl.col("own_k5").fill_null(0))
    if existing:
        df = df.with_columns((pl.col("own_k5") - 1).clip(0))
    bk = bank_year(br).rename({"year": "comp_year"})
    df = df.join(bk, on=["comp_year", "cert"], how="left").with_columns(
        pl.col("bank_mkt_dep_log").fill_null(0), pl.col("bank_mkt_branches").fill_null(0), pl.col("bank_assets_log").fill_null(0))
    df = df.with_columns(pl.Series("dist_cbd_km", haversine_km(df["lat"].to_numpy(), df["lon"].to_numpy(), *CBD)),
                         (pl.col("service_type") == 11).cast(pl.Int8).alias("svc_full_bm"),
                         (pl.col("service_type") == 12).cast(pl.Int8).alias("svc_full_retail"),
                         pl.col("is_main_office").cast(pl.Int8))
    return df


def feature_sets():
    k0 = [f"{v}_k0" for v in LODES_VARS] + ["br_k0", "dep_k0", "banks_k0"]
    lag = [f"{v}_k{k}" for v in LODES_VARS for k in RINGS if k] + [f"{c}_k{k}" for c in ("br", "dep", "banks") for k in RINGS if k]
    site = ["dist_cbd_km", "own_k5", "bank_mkt_dep_log", "bank_mkt_branches", "bank_assets_log", "svc_full_bm", "svc_full_retail", "is_main_office"]
    hist = ["dep_log_t", "dep_lag1", "dep_lag2", "growth_1", "growth_2", "age"]
    return {"k0": k0, "lag": lag, "site": site, "hist": hist}


def spatial_holdout(df, frac=0.2):
    """Hold out whole H3 res-6 parent areas (~36 km^2) with a 1-ring res-6 buffer excluded from training."""
    parents = sorted(set(h3.cell_to_parent(c, 6) for c in df["h3"].unique().to_list()))
    rng = np.random.default_rng(SEED)
    hold = set(rng.choice(parents, size=int(len(parents) * frac), replace=False).tolist())
    buffer = set()
    for p in hold:
        buffer |= set(h3.grid_disk(p, 1))
    buffer -= hold
    return hold, buffer


def build_all():
    d = load()
    ex = attach_common(build_existing(d), d, existing=True)
    nw = attach_common(build_new(d), d, existing=False)
    hold, buffer = spatial_holdout(ex)
    for name, df in (("existing", ex), ("new", nw)):
        p6 = df["h3"].map_elements(lambda c: h3.cell_to_parent(c, 6), return_dtype=pl.Utf8)
        df = df.with_columns(p6.alias("h3_r6"))
        df = df.with_columns(pl.col("h3_r6").is_in(list(hold)).alias("spatial_holdout"), pl.col("h3_r6").is_in(list(buffer)).alias("spatial_buffer"))
        df.write_parquet(PROCESSED / f"train_{name}.parquet")
        print(name, df.shape, "holdout rows", int(df["spatial_holdout"].sum()))


if __name__ == "__main__":
    build_all()
