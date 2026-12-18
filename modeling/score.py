"""Offline batch scoring for the application (no training happens on web requests).

Outputs in artifacts/serving:
  branch_forecasts.parquet   existing branches, origin 2026 -> forecasts 2027-2031 with 80% conformal intervals
  candidate_features.parquet eligible cells with origin-2026 site features (generic entrant context)
  candidate_scores.parquet   generic-entrant new-branch forecasts (ages 1-5), intervals, standalone modeled capture
  cell_layers.parquet        per res-9 cell map layers (observed / modeled / forecast fields kept distinct)
  shap_candidates.parquet    TreeSHAP top contributions for candidate forecasts
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
import polars as pl
import xgboost as xgb
import h3

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "spatial_interaction")); sys.path.insert(0, str(HERE / "baseline"))
from common import X, embeddings_for, PROCESSED, ARTIFACTS  # noqa: E402
from dataset import lodes_ring_features, comp_features, haversine_km, CBD, RINGS, HORIZONS  # noqa: E402
from train import market_totals, fill_hist  # noqa: E402
from huff import HuffModel, MIN_PER_KM, R_EARTH, to_rad  # noqa: E402

OUT = ARTIFACTS / "serving"; OUT.mkdir(parents=True, exist_ok=True)
ORIGIN = 2026


def branch_forecasts():
    ex = pl.read_parquet(PROCESSED / "train_existing.parquet").filter(pl.col("origin") == ORIGIN)
    sc = pickle.load(open(ARTIFACTS / "models" / "scorer_existing.pkl", "rb"))
    mk = market_totals()
    trail = (mk[ORIGIN] - mk[ORIGIN - 5]) / 5
    rows = []
    for h in HORIZONS:
        d = ex.with_columns(pl.lit(h).alias("h"))
        Xh = X(fill_hist(d) if sc["name"].startswith("glm") else d, sc["cols"], emb=sc["emb"])
        p = sc["model"].predict(Xh) + d["dep_log_t"].to_numpy() + h * trail
        w = sc["width"][h]
        rows.append(pl.DataFrame({"branch_id": ex["branch_id"], "year": [ORIGIN + h] * ex.height, "horizon": [h] * ex.height,
                                  "forecast_k": np.expm1(p), "lo80_k": np.expm1(p - w), "hi80_k": np.expm1(p + w)}))
    f = pl.concat(rows).with_columns(pl.lit(sc["name"]).alias("model"), pl.lit(float(np.expm1(trail))).alias("assumed_market_growth"))
    f.write_parquet(OUT / "branch_forecasts.parquet")
    return f


def candidate_features():
    cells = pl.read_parquet(PROCESSED / "cells.parquet").filter(pl.col("candidate_eligible"))
    d = cells.select("h3", "lat", "lon", "county_fips").with_columns(pl.lit(ORIGIN - 3).alias("lodes_year"), pl.lit(ORIGIN).alias("comp_year"))
    lf = lodes_ring_features(d.select("h3", "lodes_year"), pl.read_parquet(PROCESSED / "cell_lodes_year.parquet"))
    d = d.join(lf, on=["h3", "lodes_year"], how="left")
    comp = comp_features(pl.read_parquet(PROCESSED / "branch_ring_year.parquet"))
    d = d.join(comp, on=["h3", "comp_year"], how="left")
    for k in RINGS:
        d = d.with_columns(pl.col(f"br_k{k}").fill_null(0), pl.col(f"dep_k{k}").fill_null(0).log1p(), pl.col(f"banks_k{k}").fill_null(0))
    d = d.with_columns(pl.Series("dist_cbd_km", haversine_km(d["lat"].to_numpy(), d["lon"].to_numpy(), *CBD)))
    # generic entrant: median bank context among de novo openings in the training window; single full-service format
    nw = pl.read_parquet(PROCESSED / "train_new.parquet")
    for c in ("bank_mkt_dep_log", "bank_mkt_branches", "bank_assets_log"):
        d = d.with_columns(pl.lit(float(nw[c].median())).alias(c))
    d = d.with_columns(pl.lit(0).alias("own_k5"), pl.lit(1).cast(pl.Int8).alias("svc_full_bm"), pl.lit(0).cast(pl.Int8).alias("svc_full_retail"),
                       pl.lit(0).cast(pl.Int8).alias("is_main_office"))
    d.write_parquet(OUT / "candidate_features.parquet")
    return d


def candidate_scores(d, huff: HuffModel):
    sc = pickle.load(open(ARTIFACTS / "models" / "scorer_new.pkl", "rb"))
    out = d.select("h3")
    shap_rows = []
    for h in HORIZONS:
        dh = d.with_columns(pl.lit(h).alias("h"))
        Xh = X(dh, sc["cols"], emb=sc["emb"])
        p = sc["model"].predict(Xh)
        w = sc["width"][h]
        out = out.with_columns(pl.Series(f"y{h}_k", np.expm1(p)), pl.Series(f"y{h}_lo80_k", np.expm1(np.clip(p - w, 0, None))), pl.Series(f"y{h}_hi80_k", np.expm1(p + w)))
        if h == 3 and hasattr(sc["model"], "get_booster"):
            contrib = sc["model"].get_booster().predict(xgb.DMatrix(Xh), pred_contribs=True)
            names = sc["cols"] + ["horizon"] + ([f"emb_{i}" for i in range(64)] if sc["emb"] else [])
            emb_sum = contrib[:, len(sc["cols"]) + 1:-1].sum(1) if sc["emb"] else np.zeros(len(contrib))
            base = contrib[:, -1]
            top = np.argsort(-np.abs(contrib[:, :len(sc["cols"])]), axis=1)[:, :5]
            shap_rows = pl.DataFrame({"h3": d["h3"], "shap_base": base, "shap_graph_embedding_total": emb_sum,
                                      "top_features": [[{"feature": sc["cols"][j], "value": float(Xh[i, j]), "shap": float(contrib[i, j])} for j in top[i]] for i in range(len(top))]})
    out = out.with_columns(pl.lit(sc["name"]).alias("model"), (pl.col("y3_hi80_k") / pl.col("y3_lo80_k").clip(1)).log().alias("interval_log_ratio"))
    # standalone modeled capture with median attractiveness (generic entrant) against the calibrated 2026 network
    base = huff.calibrated_network()
    s = huff.simulate(base)
    denom = s["denom"]; D = s["D"]
    lat, lon = d["lat"].to_numpy(), d["lon"].to_numpy()
    ind, dist = huff.tree.query_radius(to_rad(lat, lon), r=15.0 / R_EARTH, return_distance=True)
    beta = huff.params["beta"]
    cap = np.array([(D[ii] * np.exp(-beta * dd * R_EARTH * MIN_PER_KM) / (denom[ii] + np.exp(-beta * dd * R_EARTH * MIN_PER_KM))).sum() for ii, dd in zip(ind, dist)])
    out = out.with_columns(pl.Series("standalone_capture_k", cap))
    out.write_parquet(OUT / "candidate_scores.parquet")
    if len(shap_rows):
        shap_rows.write_parquet(OUT / "shap_candidates.parquet")
    return out, s


def cell_layers(huff: HuffModel, sim, cand):
    cells = pl.read_parquet(PROCESSED / "cells.parquet")
    acs = pl.read_parquet(PROCESSED / "cell_acs.parquet")
    lodes = pl.read_parquet(PROCESSED / "cell_lodes_year.parquet").filter(pl.col("lodes_year") == 2023)
    rings = pl.read_parquet(PROCESSED / "branch_ring_year.parquet").filter(pl.col("year") == ORIGIN)
    c = cells.select("h3", "lat", "lon", "county_fips", "h3_r5", "h3_r6", "h3_r7", "h3_r8", "candidate_eligible", "n_blocks", "area_km2")
    c = c.join(acs.select("h3", "population", "households", "bg_median_hh_income", "bg_median_hh_income_moe", "hh_inc_100k_plus", "owner_no_vehicle", "renter_no_vehicle", "dominant_bg"), on="h3", how="left")
    c = c.join(lodes.select("h3", "wac_jobs", "rac_jobs", "wac_retail", "wac_finance", "wac_professional", "wac_accom_food"), on="h3", how="left")
    c = c.join(rings.select("h3", "br_k0", "dep_k0", "banks_k0", "br_k3", "br_k5"), on="h3", how="left").fill_null(0)
    # modeled demand (Huff baseline): order of huff.cells equals cells.parquet order
    hc = huff.cells.select("h3").with_columns(pl.Series("demand_potential_k", sim["D"]), pl.Series("outside_share", sim["u_cell"] / np.maximum(sim["D"], 1e-9)))
    c = c.join(hc, on="h3", how="left")
    # access: drive-minute proxy to the nearest open branch (any institution), and count of branches within 10-minute proxy
    base = huff.calibrated_network()
    from sklearn.neighbors import BallTree
    bt = BallTree(to_rad(base.fac["lat"].to_numpy(), base.fac["lon"].to_numpy()), metric="haversine")
    dist, _ = bt.query(to_rad(c["lat"].to_numpy(), c["lon"].to_numpy()), k=1)
    cnt = bt.query_radius(to_rad(c["lat"].to_numpy(), c["lon"].to_numpy()), r=(10 / MIN_PER_KM) / R_EARTH, count_only=True)
    c = c.with_columns(pl.Series("min_to_branch_proxy", dist[:, 0] * R_EARTH * MIN_PER_KM), pl.Series("branches_10min_proxy", cnt))
    c = c.join(cand.select("h3", pl.col("y3_k").alias("potential_y3_k"), "interval_log_ratio", "standalone_capture_k"), on="h3", how="left")
    c = c.with_columns(
        (pl.col("n_blocks") > 0).alias("has_census_block"),
        (pl.col("bg_median_hh_income").is_null()).alias("flag_income_suppressed"),
        (pl.col("min_to_branch_proxy") > 10).alias("flag_isolated_10min"))
    c.write_parquet(OUT / "cell_layers.parquet")
    return c


def main():
    huff = HuffModel.load()
    f = branch_forecasts(); print("branch forecasts", f.shape)
    d = candidate_features(); print("candidate features", d.shape)
    cand, sim = candidate_scores(d, huff); print("candidate scores", cand.shape)
    c = cell_layers(huff, sim, cand); print("cell layers", c.shape)
    meta = {"origin_year": ORIGIN, "sod_as_of": f"{ORIGIN}-06-30", "lodes_year_features": ORIGIN - 3, "acs_vintage": "2020-2024 5-year",
            "existing_model": f["model"][0], "candidate_model": cand["model"][0]}
    (OUT / "serving_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
