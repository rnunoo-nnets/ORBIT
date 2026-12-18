"""Download FDIC Summary of Deposits branch observations for the study area.

Source: FDIC BankFind Suite API (https://api.fdic.gov/banks/sod), public domain US Government data.
DEPSUMBR is reported in thousands of US dollars as of June 30 of YEAR.
"""
import json, time, datetime as dt
import httpx, polars as pl
from config import RAW, PROCESSED, COUNTIES, SOD_YEARS

FIELDS = ["ID", "YEAR", "CERT", "RSSDID", "RSSDHCR", "NAMEHCR", "NAMEFULL", "UNINUMBR", "BRNUM", "NAMEBR",
          "ADDRESBR", "CITYBR", "STALPBR", "ZIPBR", "STCNTYBR", "CNTYNAMB", "MSABR", "BRSERTYP", "BKCLASS",
          "DEPSUMBR", "DEPSUM", "ASSET", "SIMS_LATITUDE", "SIMS_LONGITUDE", "SIMS_PROJECTION",
          "SIMS_ESTABLISHED_DATE", "SIMS_ACQUIRED_DATE", "BRCENM", "SPECDESC", "INSURED"]
URL = "https://api.fdic.gov/banks/sod"


def fetch():
    rows = []
    with httpx.Client(timeout=120) as c:
        for year in SOD_YEARS:
            flt = f"STCNTYBR:(" + " OR ".join(COUNTIES) + f") AND YEAR:{year}"
            offset = 0
            while True:
                r = c.get(URL, params={"filters": flt, "fields": ",".join(FIELDS), "limit": 5000,
                                       "offset": offset, "format": "json"})
                if r.status_code != 200:
                    raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
                js = r.json()
                batch = [d["data"] for d in js["data"]]
                rows += batch
                total = js["meta"]["total"]
                offset += len(batch)
                if offset >= total or not batch:
                    break
                time.sleep(0.3)
            print(year, total)
    raw = RAW / "fdic_sod.json"
    raw.write_text(json.dumps(rows))
    meta = {"source": URL, "filter": "STCNTYBR in study counties, YEAR 2015-2026", "retrieved": dt.datetime.now(dt.UTC).isoformat(), "rows": len(rows),
            "units": {"DEPSUMBR": "thousands USD, June 30 of YEAR"}, "license": "US Government public data (FDIC)"}
    (RAW / "fdic_sod.meta.json").write_text(json.dumps(meta, indent=2))
    return rows


def clean(rows):
    df = pl.DataFrame(rows, infer_schema_length=None)
    df = df.with_columns(
        pl.col("YEAR").cast(pl.Int32), pl.col("UNINUMBR").cast(pl.Int64), pl.col("CERT").cast(pl.Int64),
        (pl.col("DEPSUMBR").cast(pl.Float64)).alias("deposits_k"),
        pl.col("SIMS_LATITUDE").cast(pl.Float64).alias("lat"), pl.col("SIMS_LONGITUDE").cast(pl.Float64).alias("lon"),
        pl.col("STCNTYBR").cast(pl.Utf8).str.zfill(5).alias("county_fips"),
        pl.col("BRSERTYP").cast(pl.Int32),
        pl.col("SIMS_ESTABLISHED_DATE").str.strptime(pl.Date, "%m/%d/%Y", strict=False).alias("established"),
    )
    n0 = df.height
    df = df.unique(subset=["YEAR", "UNINUMBR"], keep="first")
    # quality flags
    df = df.with_columns(
        (pl.col("lat").is_null() | pl.col("lon").is_null() | ~pl.col("lat").is_between(40, 43.5)
         | ~pl.col("lon").is_between(-89.5, -86)).alias("flag_bad_coord"),
        (pl.col("deposits_k") <= 0).alias("flag_zero_deposits"),
        (pl.col("BRNUM") == 0).alias("is_main_office"),
        (pl.col("BRSERTYP") == 11).alias("full_service_bm"),
    )
    # likely booking offices: deposits above the 99.5th percentile of that year's branches
    p995 = df.group_by("YEAR").agg(pl.col("deposits_k").quantile(0.995).alias("p995"))
    df = df.join(p995, on="YEAR").with_columns((pl.col("deposits_k") > pl.col("p995")).alias("flag_booking_outlier")).drop("p995")
    print(f"rows {n0} -> {df.height} after de-dup")
    df.write_parquet(PROCESSED / "sod_branch_year.parquet")
    print(df.group_by("YEAR").agg(pl.len(), (pl.col("deposits_k").sum() / 1e6).alias("dep_$B")).sort("YEAR"))
    print("bad coords", df["flag_bad_coord"].sum())
    return df


if __name__ == "__main__":
    p = RAW / "fdic_sod.json"
    rows = json.loads(p.read_text()) if p.exists() else fetch()
    clean(rows)
