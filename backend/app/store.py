"""In-memory data store loaded once at startup from versioned parquet/JSON artifacts (read-only)."""
import json, sys, threading
from functools import cached_property
from pathlib import Path
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
for p in ("pipelines", "modeling", "modeling/spatial_interaction", "modeling/optimization", "modeling/baseline"):
    sys.path.insert(0, str(ROOT / p))
from config import PROCESSED, ARTIFACTS, COUNTIES, MARKET_ID, MARKET_NAME  # noqa: E402
from huff import HuffModel, Network, FORMATS  # noqa: E402

SERV = ARTIFACTS / "serving"
MODELS = ARTIFACTS / "models"

LAYERS = {
    "population": {"label": "Population (ACS 2020-24, modeled allocation to H3)", "status": "observed_allocated", "unit": "people", "agg": "sum", "source": "acs"},
    "households": {"label": "Households (ACS, allocated)", "status": "observed_allocated", "unit": "households", "agg": "sum", "source": "acs"},
    "bg_median_hh_income": {"label": "Median household income (source block group; display average)", "status": "observed_source_geography", "unit": "USD", "agg": "wmean_pop", "source": "acs"},
    "wac_jobs": {"label": "Jobs located in cell (LODES 2023 WAC)", "status": "observed", "unit": "jobs", "agg": "sum", "source": "lodes"},
    "rac_jobs": {"label": "Resident workers (LODES 2023 RAC)", "status": "observed", "unit": "workers", "agg": "sum", "source": "lodes"},
    "business_activity": {"label": "Retail+professional+food jobs (LODES 2023)", "status": "observed", "unit": "jobs", "agg": "sum", "source": "lodes"},
    "br_k0": {"label": "FDIC-insured branches (SOD 2026)", "status": "observed", "unit": "branches", "agg": "sum", "source": "fdic_sod"},
    "dep_k0": {"label": "Branch-booked deposits (SOD June 30 2026)", "status": "observed", "unit": "USD thousands", "agg": "sum", "source": "fdic_sod"},
    "br_k3": {"label": "Competitive density: branches within H3 k=3 (~1 km)", "status": "derived", "unit": "branches", "agg": "mean", "source": "fdic_sod"},
    "demand_potential_k": {"label": "Modeled deposit-potential index (Huff demand proxy)", "status": "modeled", "unit": "USD thousands (normalized)", "agg": "sum", "source": "model"},
    "outside_share": {"label": "Modeled outside-option share (unserved proxy)", "status": "modeled", "unit": "share", "agg": "wmean_demand", "source": "model"},
    "potential_y3_k": {"label": "Forecast year-3 deposits for a generic new branch", "status": "forecast", "unit": "USD thousands", "agg": "mean", "source": "model"},
    "standalone_capture_k": {"label": "Modeled standalone capture of a new site (Huff)", "status": "modeled", "unit": "USD thousands", "agg": "mean", "source": "model"},
    "min_to_branch_proxy": {"label": "Drive-minute PROXY to nearest branch (not routed)", "status": "derived_proxy", "unit": "minutes", "agg": "wmean_pop", "source": "model"},
    "branches_10min_proxy": {"label": "Branches within 10-minute proxy (overlap)", "status": "derived_proxy", "unit": "branches", "agg": "mean", "source": "model"},
    "interval_log_ratio": {"label": "Forecast uncertainty (log width of 80% interval)", "status": "forecast_uncertainty", "unit": "log ratio", "agg": "mean", "source": "model"},
    "completeness": {"label": "Data completeness (share of key fields present)", "status": "quality", "unit": "share", "agg": "mean", "source": "quality"},
}


class Store:
    _inst = None
    _lock = threading.Lock()

    @classmethod
    def get(cls):
        with cls._lock:
            if cls._inst is None:
                cls._inst = Store()
            return cls._inst

    def __init__(self):
        self.meta = json.loads((SERV / "serving_meta.json").read_text())
        cells = pl.read_parquet(SERV / "cell_layers.parquet")
        cells = cells.with_columns((pl.col("wac_retail") + pl.col("wac_professional") + pl.col("wac_accom_food")).alias("business_activity"),
                                   ((pl.col("population") > 0).cast(pl.Float64) + pl.col("bg_median_hh_income").is_not_null().cast(pl.Float64)
                                    + (pl.col("n_blocks") > 0).cast(pl.Float64)).truediv(3).alias("completeness"))
        self.cells = cells
        self.cell_pos = {c: i for i, c in enumerate(cells["h3"].to_list())}
        self.branches = pl.read_parquet(PROCESSED / "branches.parquet").filter(pl.col("in_study_cells"))
        self.forecasts = pl.read_parquet(SERV / "branch_forecasts.parquet")
        self.cand = pl.read_parquet(SERV / "candidate_scores.parquet")
        self.cand_feat = pl.read_parquet(SERV / "candidate_features.parquet")
        self.shap = pl.read_parquet(SERV / "shap_candidates.parquet") if (SERV / "shap_candidates.parquet").exists() else None
        self.acs = pl.read_parquet(PROCESSED / "cell_acs.parquet")
        self.quality = json.loads((PROCESSED / "quality_report.json").read_text())
        self.huff = HuffModel.load()
        self.base = self.huff.calibrated_network()
        self.base_sim = self.huff.simulate(self.base)
        self.latest_year = int(self.branches["year"].max())

    # --------- helpers ---------
    def bank_table(self, year=None):
        y = year or self.latest_year
        b = self.branches.filter(pl.col("year") == y)
        tot = b["deposits_k"].sum()
        return (b.group_by("cert").agg(pl.col("bank_name").first(), pl.col("holding_company").first(), pl.len().alias("branches"),
                                       pl.col("deposits_k").sum(), pl.col("bank_assets_k").max())
                .with_columns((pl.col("deposits_k") / tot).alias("market_share")).sort("deposits_k", descending=True))

    @cached_property
    def sources(self):
        man = json.loads((ROOT / "data" / "raw" / "census_manifest.json").read_text())
        fd = json.loads((ROOT / "data" / "raw" / "fdic_sod.meta.json").read_text())
        retrieved = max(m["retrieved"] for m in man)
        return [
            {"id": "fdic_sod", "name": "FDIC Summary of Deposits (BankFind API)", "url": fd["source"], "vintage": "June 30, 2012-2026 (annual)", "retrieved": fd["retrieved"],
             "granularity": "branch (point)", "units": "deposits in USD thousands", "license": "US Government public data", "rows": fd["rows"],
             "limitations": "Branch-booked deposits as of June 30; not customer residence, transactions, visits, account production or profitability. Coverage: FDIC-insured institutions only (no credit unions)."},
            {"id": "acs", "name": "ACS 5-year table-based summary file (B01003, B11001, B19001, B19013, B25003, B25044, B23025, B25077, B01002)",
             "url": "https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/", "vintage": "2020-2024 5-year (released Dec 2025)", "retrieved": retrieved,
             "granularity": "block group -> H3 res 9 (allocated by LODES resident-worker block weights)", "units": "counts / USD", "license": "US Government public data",
             "limitations": "Used for current scoring and display only (no point-in-time table-based ACS before 2021). Medians are kept at source block group. Margins of error retained for median income."},
            {"id": "lodes", "name": "LEHD LODES8 (OD, RAC, WAC; JT00)", "url": "https://lehd.ces.census.gov/data/lodes/LODES8/", "vintage": "2012-2024", "retrieved": retrieved,
             "granularity": "2020 census block -> H3 res 9", "units": "jobs", "license": "US Government public data",
             "limitations": "Commuting flows are job-to-residence links, not banking visits. Model features use LODES year T-3 for origin T."},
            {"id": "tiger_cb", "name": "Census cartographic boundary counties (cb_2023_us_county_500k)", "url": "https://www2.census.gov/geo/tiger/GENZ2023/shp/", "vintage": "2023",
             "retrieved": retrieved, "granularity": "county polygons", "license": "US Government public data", "limitations": "Generalized boundaries (1:500k) used for H3 polyfill."},
            {"id": "osm", "name": "OpenStreetMap (Geofabrik extracts)", "url": "https://download.geofabrik.de/", "vintage": "not ingested", "retrieved": None, "granularity": "-",
             "license": "ODbL", "limitations": "NOT INGESTED in this slice: the download host dropped connections from the build environment. No OSM-derived features are used; basemap tiles in the browser come from OpenFreeMap (OSM data, attribution shown)."},
            {"id": "cbp", "name": "Census County Business Patterns", "url": "https://www.census.gov/programs-surveys/cbp.html", "vintage": "not ingested", "retrieved": None, "granularity": "-",
             "license": "US Government public data", "limitations": "Not ingested in this slice; LODES WAC sector jobs are used for business activity instead."},
        ]


def safe_float(x):
    try:
        if x is None:
            return None
        v = float(x)
        return None if (np.isnan(v) or np.isinf(v)) else v
    except Exception:
        return None
