"""Build H3 resolution-9 cell tables, point-in-time LODES features, ACS allocations and branch-year tables.

Outputs (data/processed):
  cells.parquet               one row per res-9 cell in the study area (geometry metadata, eligibility, parents)
  blocks.parquet              census block -> cell crosswalk (LODES8 xwalk centroids, 2020 blocks)
  cell_lodes_year.parquet     LODES RAC/WAC aggregates per cell and LODES year
  cell_acs.parquet            ACS 2020-2024 5-year allocations (additive) + source-geography medians
  branches.parquet            branch-year observations with h3 cell and coordinate provenance
  branch_ring_year.parquet    per (cell, SOD year): branch counts / deposits in k-rings 0,1,2,3,5
  quality_report.json         reconciliation checks (totals preserved, coverage)
"""
import json
import numpy as np
import polars as pl
import geopandas as gpd
import h3
from config import RAW, PROCESSED, COUNTIES, STATES, H3_RES

RINGS = [0, 1, 2, 3, 5]
Q = {}


def study_cells():
    gdf = gpd.read_file(f"zip://{RAW}/census/cb_2023_us_county_500k.zip")
    gdf = gdf[gdf["GEOID"].isin(COUNTIES)].to_crs(4326)
    rows = []
    for geoid, geom in zip(gdf["GEOID"], gdf.geometry):
        polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
        for p in polys:
            shape = h3.geo_to_h3shape(p.__geo_interface__)
            for c in h3.h3shape_to_cells(shape, H3_RES):
                rows.append((c, geoid))
    df = pl.DataFrame(rows, schema=["h3", "county_fips"], orient="row").unique("h3", keep="first")
    Q["county_area_km2"] = {g: float(a) / 1e6 for g, a in zip(gdf["GEOID"], gdf.to_crs(5070).area)}
    return df


def blocks():
    frames = []
    for st in STATES.values():
        x = pl.read_csv(RAW / "lodes" / f"{st}_xwalk.csv.gz", columns=["tabblk2020", "cty", "bgrp", "trct", "blklatdd", "blklondd"],
                        schema_overrides={"tabblk2020": pl.Utf8, "cty": pl.Utf8, "bgrp": pl.Utf8, "trct": pl.Utf8})
        frames.append(x)
    b = pl.concat(frames).filter(pl.col("cty").is_in(list(COUNTIES)))
    b = b.with_columns(pl.struct(["blklatdd", "blklondd"]).map_elements(
        lambda s: h3.latlng_to_cell(s["blklatdd"], s["blklondd"], H3_RES), return_dtype=pl.Utf8).alias("h3"))
    return b.rename({"tabblk2020": "block", "cty": "county_fips", "bgrp": "bg", "trct": "tract"})


def lodes_year(blk):
    keep = blk.select("block", "h3")
    out = []
    for y in range(2012, 2025):
        parts = {}
        for kind, idc in (("rac", "h_geocode"), ("wac", "w_geocode")):
            fr = []
            for st in STATES.values():
                fr.append(pl.read_csv(RAW / "lodes" / f"{st}_{kind}_S000_JT00_{y}.csv.gz", schema_overrides={idc: pl.Utf8}))
            d = pl.concat(fr, how="diagonal").rename({idc: "block"})
            cols = {"C000": f"{kind}_jobs", "CE01": f"{kind}_earn_low", "CE02": f"{kind}_earn_mid", "CE03": f"{kind}_earn_high",
                    "CNS07": f"{kind}_retail", "CNS10": f"{kind}_finance", "CNS12": f"{kind}_professional",
                    "CNS16": f"{kind}_health", "CNS18": f"{kind}_accom_food", "CA01": f"{kind}_age_u30", "CA03": f"{kind}_age_55p"}
            d = d.select(["block"] + list(cols)).rename(cols)
            d = d.join(keep, on="block").drop("block").group_by("h3").sum()
            parts[kind] = d
        m = parts["rac"].join(parts["wac"], on="h3", how="full", coalesce=True).fill_null(0).with_columns(pl.lit(y).alias("lodes_year"))
        out.append(m)
    return pl.concat(out)


def read_acs(table, cols):
    p = RAW / "acs" / f"acsdt5y2024-{table}.dat"
    df = pl.read_csv(p, separator="|", infer_schema_length=0)
    df = df.filter(pl.col("GEO_ID").str.starts_with("1500000US17") | pl.col("GEO_ID").str.starts_with("1500000US18"))
    df = df.with_columns(pl.col("GEO_ID").str.slice(9).alias("bg"))
    sel = {f"{table.upper()}_{c}": n for c, n in cols.items()}
    return df.select(["bg"] + list(sel)).rename(sel).with_columns([pl.col(n).cast(pl.Float64, strict=False) for n in sel.values()])


def acs(blk, lodes):
    # residential weights: LODES 2022 RAC workers + 1 (floor so every block can carry residents); documented as modeled allocation
    rac = lodes.filter(pl.col("lodes_year") == 2022).select("h3", "rac_jobs")
    w = blk.select("block", "bg", "h3")
    # block-level RAC needed for weights -> recompute from raw
    fr = [pl.read_csv(RAW / "lodes" / f"{st}_rac_S000_JT00_2022.csv.gz", columns=["h_geocode", "C000"], schema_overrides={"h_geocode": pl.Utf8}) for st in STATES.values()]
    r = pl.concat(fr).rename({"h_geocode": "block", "C000": "w"})
    w = w.join(r, on="block", how="left").with_columns((pl.col("w").fill_null(0) + 1).alias("w"))
    w = w.with_columns((pl.col("w") / pl.col("w").sum().over("bg")).alias("share"))
    additive = read_acs("b01003", {"E001": "population"}).join(
        read_acs("b11001", {"E001": "households"}), on="bg", how="full", coalesce=True).join(
        read_acs("b25003", {"E002": "owner_hh", "E003": "renter_hh"}), on="bg", how="full", coalesce=True).join(
        read_acs("b25044", {"E003": "owner_no_vehicle", "E010": "renter_no_vehicle"}), on="bg", how="full", coalesce=True).join(
        read_acs("b23025", {"E004": "employed", "E005": "unemployed", "E002": "labor_force"}), on="bg", how="full", coalesce=True)
    inc = read_acs("b19001", {f"E{i:03d}": f"inc_{i}" for i in range(2, 18)})
    # bracket midpoints (USD) for an aggregate income estimate; top bracket ($200k+) assumed $300k (documented assumption)
    mids = [5000, 12500, 17500, 22500, 27500, 32500, 37500, 42500, 47500, 55000, 67500, 87500, 112500, 137500, 175000, 300000]
    inc = inc.with_columns(sum(pl.col(f"inc_{i}") * m for i, m in zip(range(2, 18), mids)).alias("agg_income_est"),
                           (pl.col("inc_14") + pl.col("inc_15") + pl.col("inc_16") + pl.col("inc_17")).alias("hh_inc_100k_plus"),
                           (pl.col("inc_2") + pl.col("inc_3") + pl.col("inc_4") + pl.col("inc_5") + pl.col("inc_6")).alias("hh_inc_u30k")).select("bg", "agg_income_est", "hh_inc_100k_plus", "hh_inc_u30k")
    additive = additive.join(inc, on="bg", how="left").fill_null(0)
    addcols = [c for c in additive.columns if c != "bg"]
    bgs_in = w.select("bg").unique()
    src_tot = additive.join(bgs_in, on="bg").select(addcols).sum()
    cell = w.join(additive, on="bg").with_columns([pl.col(c) * pl.col("share") for c in addcols]).group_by("h3").agg([pl.col(c).sum() for c in addcols])
    cell_tot = cell.select(addcols).sum()
    Q["acs_total_preservation"] = {c: {"source_bg_total": float(src_tot[c][0]), "allocated_total": float(cell_tot[c][0])} for c in ["population", "households", "agg_income_est"]}
    # nonadditive: median household income and median home value retained at source BG; cell takes dominant BG's value
    med = read_acs("b19013", {"E001": "bg_median_hh_income", "M001": "bg_median_hh_income_moe"}).join(
        read_acs("b25077", {"E001": "bg_median_home_value"}), on="bg", how="full", coalesce=True).join(
        read_acs("b01002", {"E001": "bg_median_age"}), on="bg", how="full", coalesce=True)
    dom = w.group_by(["h3", "bg"]).agg(pl.col("w").sum()).sort("w", descending=True).group_by("h3").first().select("h3", pl.col("bg").alias("dominant_bg"))
    cell = cell.join(dom, on="h3").join(med.rename({"bg": "dominant_bg"}), on="dominant_bg", how="left")
    # negative sentinel values (ACS jam values) -> null
    for c in ["bg_median_hh_income", "bg_median_hh_income_moe", "bg_median_home_value", "bg_median_age"]:
        cell = cell.with_columns(pl.when(pl.col(c) < 0).then(None).otherwise(pl.col(c)).alias(c))
    return cell.with_columns(pl.lit("ACS 2020-2024 5-year (vintage 2024, released Dec 2025)").alias("acs_vintage"))


def branches(cells):
    raw = json.loads((RAW / "fdic_sod.json").read_text())
    df = pl.DataFrame(raw, infer_schema_length=None).with_columns(
        pl.col("YEAR").cast(pl.Int32).alias("year"), pl.col("UNINUMBR").cast(pl.Int64).alias("branch_id"),
        pl.col("CERT").cast(pl.Int64).alias("cert"), pl.col("DEPSUMBR").cast(pl.Float64).alias("deposits_k"),
        pl.col("SIMS_LATITUDE").cast(pl.Float64).alias("lat"), pl.col("SIMS_LONGITUDE").cast(pl.Float64).alias("lon"),
        pl.col("STCNTYBR").cast(pl.Utf8).str.zfill(5).alias("county_fips"), pl.col("BRSERTYP").cast(pl.Int32).alias("service_type"),
        pl.col("BRNUM").cast(pl.Int64).alias("brnum"), pl.col("ASSET").cast(pl.Float64).alias("bank_assets_k"),
        pl.col("SIMS_ESTABLISHED_DATE").str.strptime(pl.Date, "%m/%d/%Y", strict=False).alias("established"),
        pl.col("SIMS_ACQUIRED_DATE").str.strptime(pl.Date, "%m/%d/%Y", strict=False).alias("acquired"),
    ).unique(["year", "branch_id"], keep="first")
    ok = pl.col("lat").is_between(40.0, 43.5) & pl.col("lon").is_between(-89.6, -86.0)
    df = df.with_columns(pl.when(ok).then(pl.lit("fdic_sims_same_year")).otherwise(None).alias("coord_source"))
    # backfill missing/invalid coordinates from the nearest year with a valid geocode for the same branch number
    good = df.filter(ok).select("branch_id", "year", "lat", "lon")
    bad = df.filter(~ok | pl.col("lat").is_null())
    if bad.height:
        fill = bad.select("branch_id", "year").join(good.rename({"year": "y2", "lat": "lat2", "lon": "lon2"}), on="branch_id")
        fill = fill.with_columns((pl.col("year") - pl.col("y2")).abs().alias("d")).sort("d").group_by(["branch_id", "year"]).first()
        df = df.join(fill.select("branch_id", "year", "lat2", "lon2"), on=["branch_id", "year"], how="left").with_columns(
            pl.when(ok).then(pl.col("lat")).otherwise(pl.col("lat2")).alias("lat"),
            pl.when(ok).then(pl.col("lon")).otherwise(pl.col("lon2")).alias("lon"),
            pl.when(ok).then(pl.col("coord_source")).when(pl.col("lat2").is_not_null()).then(pl.lit("fdic_sims_other_year")).otherwise(None).alias("coord_source")).drop("lat2", "lon2")
    Q["branch_coords"] = df.group_by("coord_source").len().to_dicts()
    df = df.filter(pl.col("lat").is_not_null())
    df = df.with_columns(pl.struct(["lat", "lon"]).map_elements(lambda s: h3.latlng_to_cell(s["lat"], s["lon"], H3_RES), return_dtype=pl.Utf8).alias("h3"))
    p995 = df.group_by("year").agg(pl.col("deposits_k").quantile(0.995).alias("p995"))
    df = df.join(p995, on="year").with_columns(
        (pl.col("deposits_k") > pl.col("p995")).alias("flag_booking_outlier"),
        (pl.col("deposits_k") <= 0).alias("flag_zero_deposits"),
        (pl.col("brnum") == 0).alias("is_main_office")).drop("p995")
    df = df.with_columns(pl.col("h3").is_in(cells["h3"].implode()).alias("in_study_cells"))
    keep = ["year", "branch_id", "cert", "RSSDID", "RSSDHCR", "NAMEHCR", "NAMEFULL", "NAMEBR", "ADDRESBR", "CITYBR", "STALPBR", "ZIPBR",
            "county_fips", "CNTYNAMB", "service_type", "BKCLASS", "SPECDESC", "deposits_k", "lat", "lon", "coord_source", "h3",
            "established", "acquired", "brnum", "bank_assets_k", "is_main_office", "flag_booking_outlier", "flag_zero_deposits", "in_study_cells"]
    df = df.select(keep).rename({"RSSDID": "rssd", "RSSDHCR": "rssd_hc", "NAMEHCR": "holding_company", "NAMEFULL": "bank_name",
                                 "NAMEBR": "branch_name", "ADDRESBR": "address", "CITYBR": "city", "STALPBR": "state", "ZIPBR": "zip",
                                 "CNTYNAMB": "county_name", "BKCLASS": "bank_class", "SPECDESC": "specialty"})
    # longitudinal events (first/last observation; established date distinguishes de novo openings from acquired branches)
    span = df.group_by("branch_id").agg(pl.col("year").min().alias("first_year"), pl.col("year").max().alias("last_year"),
                                        pl.col("cert").n_unique().alias("n_certs"))
    df = df.join(span, on="branch_id")
    df = df.with_columns(
        ((pl.col("first_year") > 2012) & pl.col("established").is_not_null() &
         (pl.col("established") > pl.date(2000, 1, 1)) &
         ((pl.col("first_year").cast(pl.Int32) - pl.col("established").dt.year()) <= 1) &
         (pl.col("established") <= pl.date(2100, 1, 1))).alias("de_novo_in_window"))
    return df


def ring_counts(br):
    rows = []
    for y in br["year"].unique().to_list():
        b = br.filter((pl.col("year") == y) & ~pl.col("flag_zero_deposits"))
        rec = []
        for h, dep, cert in zip(b["h3"], b["deposits_k"], b["cert"]):
            for k in RINGS:
                for c in (h3.grid_ring(h, k) if k > 0 else [h]):
                    rec.append((c, k, dep, cert))
        d = pl.DataFrame(rec, schema=["h3", "ring", "dep", "cert"], orient="row")
        out = None
        for k in RINGS:
            dk = d.filter(pl.col("ring") <= k).group_by("h3").agg(pl.len().alias(f"br_k{k}"), pl.col("dep").sum().alias(f"dep_k{k}"),
                                                                    pl.col("cert").n_unique().alias(f"banks_k{k}"))
            out = dk if out is None else out.join(dk, on="h3", how="full", coalesce=True)
        rows.append(out.fill_null(0).with_columns(pl.lit(y).cast(pl.Int32).alias("year")))
    return pl.concat(rows)


def main():
    cells = study_cells()
    blk = blocks()
    # cells from block centroids outside the polyfill (edge effects) are added so that no block is dropped
    extra = blk.select("h3", "county_fips").unique("h3").join(cells, on="h3", how="anti")
    cells = pl.concat([cells, extra])
    nblk = blk.group_by("h3").len("n_blocks")
    cells = cells.join(nblk, on="h3", how="left").with_columns(pl.col("n_blocks").fill_null(0))
    land = set(cells.filter(pl.col("n_blocks") > 0)["h3"].to_list())
    near_land = [any(n in land for n in h3.grid_disk(c, 1)) for c in cells["h3"]]
    ll = [h3.cell_to_latlng(c) for c in cells["h3"]]
    cells = cells.with_columns(
        pl.Series("lat", [a for a, _ in ll]), pl.Series("lon", [b for _, b in ll]),
        pl.Series("near_block", near_land),
        *[pl.col("h3").map_elements(lambda c, r=r: h3.cell_to_parent(c, r), return_dtype=pl.Utf8).alias(f"h3_r{r}") for r in (5, 6, 7, 8)],
        pl.col("h3").map_elements(lambda c: h3.cell_area(c, "km^2"), return_dtype=pl.Float64).alias("area_km2"))
    # keep demand cells: any cell with or adjacent to a census block centroid (drops open water / Lake Michigan)
    n_all = cells.height
    cells = cells.filter(pl.col("near_block"))
    Q["cells"] = {"polyfill_plus_block_cells": n_all, "retained_land_proxy": cells.height,
                  "dropped_no_block_within_k1": n_all - cells.height}
    lodes = lodes_year(blk)
    acs_cells = acs(blk, lodes)
    br = branches(cells)
    rings = ring_counts(br)
    # candidate eligibility: has a block centroid itself and nonzero residents or jobs (latest LODES), not water
    latest = lodes.filter(pl.col("lodes_year") == 2023).select("h3", "rac_jobs", "wac_jobs")
    cells = cells.join(latest, on="h3", how="left").fill_null(0).with_columns(
        ((pl.col("n_blocks") > 0) & ((pl.col("rac_jobs") + pl.col("wac_jobs")) > 0)).alias("candidate_eligible")).drop("rac_jobs", "wac_jobs")
    cells.write_parquet(PROCESSED / "cells.parquet")
    blk.write_parquet(PROCESSED / "blocks.parquet")
    lodes.write_parquet(PROCESSED / "cell_lodes_year.parquet")
    acs_cells.write_parquet(PROCESSED / "cell_acs.parquet")
    br.write_parquet(PROCESSED / "branches.parquet")
    rings.write_parquet(PROCESSED / "branch_ring_year.parquet")
    Q["branches"] = {"rows": br.height, "in_study_cells": int(br["in_study_cells"].sum()), "distinct": br["branch_id"].n_unique(),
                     "de_novo_openings": int(br.filter(pl.col("de_novo_in_window") & (pl.col("year") == pl.col("first_year"))).height)}
    Q["lodes_rows"] = lodes.height
    Q["candidate_eligible_cells"] = int(cells["candidate_eligible"].sum())
    (PROCESSED / "quality_report.json").write_text(json.dumps(Q, indent=2, default=str))
    print(json.dumps(Q, indent=2, default=str))


if __name__ == "__main__":
    main()
