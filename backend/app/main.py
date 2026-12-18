"""ORBIT API (FastAPI). Read-mostly analytics over versioned artifacts + bounded simulation/optimization jobs."""
import json, os, time
from collections import defaultdict, deque
from typing import Literal, Optional
import numpy as np
import polars as pl
import h3
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from .store import Store, LAYERS, MODELS, MARKET_ID, MARKET_NAME, COUNTIES, FORMATS, safe_float
from . import jobs, scenarios, twin, copilot

app = FastAPI(title="ORBIT API", version="0.1.0",
              description="ORBIT by NNETS LLC: independent public-data research prototype. Observed (FDIC/Census) data, model forecasts and "
                          "simulations are labeled separately. Not an official product of any bank.")
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("ORBIT_CORS", "*").split(","), allow_methods=["GET", "POST", "PUT", "DELETE"], allow_headers=["*"])

_hits = defaultdict(deque)
RATE = {"POST": (30, 60.0)}  # max 30 POSTs per 60 s per client


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    if request.method in RATE:
        n, win = RATE[request.method]
        key = request.client.host if request.client else "anon"
        dq = _hits[key]; now = time.time()
        while dq and now - dq[0] > win:
            dq.popleft()
        if len(dq) >= n:
            return JSONResponse({"detail": "rate limit exceeded"}, status_code=429)
        dq.append(now)
    return await call_next(request)


def st():
    return Store.get()


def clean(d):
    if isinstance(d, dict):
        return {k: clean(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [clean(v) for v in d]
    if isinstance(d, (np.floating, float)):
        return safe_float(d)
    if isinstance(d, np.integer):
        return int(d)
    if isinstance(d, np.ndarray):
        return clean(d.tolist())
    return d


@app.on_event("startup")
def _load():
    st()


@app.get("/api/health")
def health():
    s = st()
    return {"status": "ok", "market": MARKET_ID, "cells": s.cells.height, "branches_latest": int(s.branches.filter(pl.col("year") == s.latest_year).height),
            "sod_as_of": f"{s.latest_year}-06-30", "models_loaded": True, "huff_conservation_err": s.base_sim["conservation_max_abs_err"]}


@app.get("/api/markets")
def markets():
    s = st()
    return [{"id": MARKET_ID, "name": MARKET_NAME, "counties": [{"fips": k, "name": v} for k, v in COUNTIES.items()], "h3_resolution": 9,
             "cells": s.cells.height, "bbox": [float(s.cells["lon"].min()), float(s.cells["lat"].min()), float(s.cells["lon"].max()), float(s.cells["lat"].max())],
             "sod_years": sorted(s.branches["year"].unique().to_list()), "coverage_note": "IL/IN portion of CBSA 16980 (Kenosha, WI excluded). FDIC-insured institutions only."}]


@app.get("/api/banks")
def banks(year: Optional[int] = None, limit: int = Query(200, le=500)):
    return clean(st().bank_table(year).head(limit).to_dicts())


@app.get("/api/branches")
def branches(year: Optional[int] = None, cert: Optional[int] = None, county: Optional[str] = None, service_type: Optional[int] = None,
             min_deposits_k: Optional[float] = None, max_deposits_k: Optional[float] = None, bbox: Optional[str] = None,
             limit: int = Query(5000, le=5000), offset: int = 0):
    s = st(); y = year or s.latest_year
    b = s.branches.filter(pl.col("year") == y)
    if cert: b = b.filter(pl.col("cert") == cert)
    if county: b = b.filter(pl.col("county_fips") == county)
    if service_type: b = b.filter(pl.col("service_type") == service_type)
    if min_deposits_k is not None: b = b.filter(pl.col("deposits_k") >= min_deposits_k)
    if max_deposits_k is not None: b = b.filter(pl.col("deposits_k") <= max_deposits_k)
    if bbox:
        x0, y0, x1, y1 = map(float, bbox.split(","))
        b = b.filter(pl.col("lon").is_between(x0, x1) & pl.col("lat").is_between(y0, y1))
    total = b.height
    cols = ["branch_id", "cert", "bank_name", "branch_name", "address", "city", "state", "county_fips", "service_type", "deposits_k", "lat", "lon", "h3",
            "is_main_office", "flag_booking_outlier", "coord_source", "established"]
    rows = b.sort("deposits_k", descending=True).slice(offset, limit).select(cols).with_columns(pl.col("established").cast(pl.Utf8)).to_dicts()
    return clean({"year": y, "total": total, "offset": offset, "items": rows, "status": "observed (FDIC SOD, June 30)"})


@app.get("/api/branches/{branch_id}")
def branch(branch_id: int):
    s = st()
    b = s.branches.filter(pl.col("branch_id") == branch_id).sort("year")
    if not b.height:
        raise HTTPException(404, "branch not found")
    last = b.row(-1, named=True)
    hist = b.select("year", "deposits_k", "cert", "bank_name", "flag_booking_outlier").to_dicts()
    f = s.base.fac
    out = {"profile": {k: (str(v) if k in ("established", "acquired") else v) for k, v in last.items()}, "history": hist, "history_status": "observed (FDIC SOD)"}
    fidm = f.with_row_index("i").filter(pl.col("branch_id") == branch_id)
    if fidm.height:
        fid = int(fidm["i"][0])
        ii, jj, tt, q = s.base_sim["pairs"]
        m = jj == fid
        ci, qq, tm = ii[m], q[m], tt[m]
        order = np.argsort(-qq)[:400]
        cells = s.cells["h3"].to_numpy()
        out["catchment"] = {"cells": [{"h3": cells[ci[k]], "modeled_k": float(qq[k]), "minutes_proxy": float(tm[k])} for k in order],
                            "modeled_total_k": float(s.base_sim["q_fac"][fid]), "attractiveness": float(f["attract"][fid]),
                            "label": "modeled Huff catchment (hypothetical allocation, not observed customers)"}
        lat, lon = last["lat"], last["lon"]
        cur = s.branches.filter(pl.col("year") == s.latest_year)
        d = 2 * 6371.0088 * np.arcsin(np.sqrt(np.sin(np.radians(cur["lat"].to_numpy() - lat) / 2) ** 2 + np.cos(np.radians(lat)) * np.cos(np.radians(cur["lat"].to_numpy())) * np.sin(np.radians(cur["lon"].to_numpy() - lon) / 2) ** 2))
        cur = cur.with_columns(pl.Series("km", d)).filter((pl.col("km") <= 5) & (pl.col("branch_id") != branch_id)).sort("km")
        out["neighbors"] = {"own_bank": cur.filter(pl.col("cert") == last["cert"]).select("branch_id", "branch_name", "deposits_k", "km").head(20).to_dicts(),
                            "competitors": cur.filter(pl.col("cert") != last["cert"]).select("branch_id", "bank_name", "deposits_k", "km").head(30).to_dicts()}
    fc = s.forecasts.filter(pl.col("branch_id") == branch_id).sort("year")
    if fc.height:
        out["forecast"] = fc.to_dicts(); out["forecast_status"] = "forecast (model " + fc["model"][0] + "), 80% split-conformal interval"
        # MOB 1-60: SIMULATED monthly interpolation between annual anchors (log-linear); never observed or validated monthly
        anchors = [float(last["deposits_k"])] + fc["forecast_k"].to_list()
        mob = []
        for mth in range(1, 61):
            k, r = divmod(mth, 12)
            a0, a1 = anchors[min(k, 5)], anchors[min(k + 1, 5)]
            mob.append({"month": mth, "deposits_k": float(np.exp(np.log(max(a0, 1)) + (np.log(max(a1, 1)) - np.log(max(a0, 1))) * r / 12))})
        out["mob_simulated"] = {"points": mob, "label": "SIMULATED: log-linear interpolation of annual forecast anchors; not observed monthly data"}
    ci = s.cell_pos.get(last["h3"])
    if ci is not None:
        row = s.cells.row(ci, named=True)
        out["access"] = {"branches_10min_proxy": row["branches_10min_proxy"], "population_cell": row["population"], "label": "drive-minute proxy (haversine x 1.3 / 40 km/h)"}
    return clean(out)


@app.get("/api/branches/{branch_id}/forecast")
def branch_forecast(branch_id: int):
    fc = st().forecasts.filter(pl.col("branch_id") == branch_id).sort("year")
    if not fc.height:
        raise HTTPException(404, "no forecast (branch not in 2026 network or excluded as booking outlier/zero deposits)")
    return clean({"items": fc.to_dicts(), "status": "forecast"})


@app.get("/api/h3/layers")
def h3_layers(layer: Optional[str] = None, res: int = Query(8, ge=5, le=9), bbox: Optional[str] = None, limit: int = Query(40000, le=60000)):
    s = st()
    if layer is None:
        return {"layers": LAYERS, "note": "status distinguishes observed, derived, modeled and forecast values"}
    if layer not in LAYERS:
        raise HTTPException(400, f"unknown layer; options: {list(LAYERS)}")
    c = s.cells
    if bbox:
        x0, y0, x1, y1 = map(float, bbox.split(","))
        c = c.filter(pl.col("lon").is_between(x0, x1) & pl.col("lat").is_between(y0, y1))
    if res == 9 and c.height > limit:
        raise HTTPException(400, f"{c.height} res-9 cells in view; zoom in or request a coarser resolution")
    agg = LAYERS[layer]["agg"]
    key = "h3" if res == 9 else f"h3_r{res}"
    v = pl.col(layer).cast(pl.Float64)
    if agg == "sum": e = v.sum()
    elif agg == "mean": e = v.mean()
    elif agg == "wmean_pop": e = (v * pl.col("population")).sum() / pl.col("population").sum()
    else: e = (v * pl.col("demand_potential_k")).sum() / pl.col("demand_potential_k").sum()
    g = c.group_by(key).agg(e.alias("value")).rename({key: "h3"}).filter(pl.col("value").is_not_null() & pl.col("value").is_not_nan())
    vals = g["value"].to_numpy()
    q = {k: float(np.quantile(vals, p)) for k, p in (("p05", .05), ("p50", .5), ("p95", .95))} if len(vals) else {}
    return clean({"layer": layer, "meta": LAYERS[layer], "res": res, "n": g.height, "quantiles": q, "items": g.to_dicts()})


@app.get("/api/h3/{cell_id}")
def h3_cell(cell_id: str):
    s = st()
    if not h3.is_valid_cell(cell_id):
        raise HTTPException(400, "invalid H3 index")
    if h3.get_resolution(cell_id) != 9:
        raise HTTPException(400, "detail is available for resolution-9 cells; aggregate layers via /api/h3/layers")
    i = s.cell_pos.get(cell_id)
    if i is None:
        raise HTTPException(404, "cell outside the study area or dropped as water (no census block within 1 ring)")
    row = s.cells.row(i, named=True)
    out = {"h3": cell_id, "resolution": 9, "boundary": [list(p) for p in h3.cell_to_boundary(cell_id)], "centroid": [row["lat"], row["lon"]],
           "parents": {f"r{r}": row[f"h3_r{r}"] for r in (5, 6, 7, 8)}, "area_km2": row["area_km2"], "county_fips": row["county_fips"],
           "demographics": {"population": row["population"], "households": row["households"], "bg_median_hh_income": row["bg_median_hh_income"],
                            "bg_median_hh_income_moe": row["bg_median_hh_income_moe"], "hh_inc_100k_plus": row["hh_inc_100k_plus"],
                            "source": "ACS 2020-2024 5-year; additive counts allocated from block group by LODES resident-worker block weights; medians are the dominant block group's value",
                            "dominant_block_group": row["dominant_bg"]},
           "employment": {"jobs_in_cell": row["wac_jobs"], "resident_workers": row["rac_jobs"], "retail_jobs": row["wac_retail"], "finance_jobs": row["wac_finance"], "source": "LODES8 2023"},
           "banking": {"branches_in_cell": row["br_k0"], "deposits_in_cell_k": row["dep_k0"], "branches_k3": row["br_k3"], "branches_10min_proxy": row["branches_10min_proxy"],
                       "minutes_to_nearest_branch_proxy": row["min_to_branch_proxy"], "source": "FDIC SOD June 30 2026"},
           "modeled": {"demand_potential_k": row["demand_potential_k"], "outside_share": row["outside_share"], "status": "modeled (Huff demand proxy)"},
           "eligibility": {"candidate_eligible": row["candidate_eligible"], "has_census_block": row["has_census_block"],
                           "rule": "eligible if the cell contains a 2020 census block centroid and has residents or jobs (LODES 2023); not a verified parcel"},
           "quality_flags": {"income_suppressed": row["flag_income_suppressed"], "isolated_10min": row["flag_isolated_10min"], "completeness": row["completeness"]}}
    c = s.cand.filter(pl.col("h3") == cell_id)
    if c.height:
        out["site_forecast"] = {**c.row(0, named=True), "status": "forecast for a hypothetical generic new branch (median entrant bank context)"}
        if s.shap is not None:
            sh = s.shap.filter(pl.col("h3") == cell_id)
            if sh.height:
                out["explanation"] = {**sh.row(0, named=True), "method": "TreeSHAP (XGBoost pred_contribs) on log1p year-3 deposits; attribution, not causation"}
    return clean(out)


@app.get("/api/candidates")
def candidates(sort: Literal["y3_k", "standalone_capture_k", "interval_log_ratio"] = "y3_k", county: Optional[str] = None, cert: Optional[int] = None,
               bbox: Optional[str] = None, limit: int = Query(50, le=500), offset: int = 0, exclude: Optional[str] = None):
    s = st()
    c = s.cand.join(s.cells.select("h3", "lat", "lon", "county_fips", "population", "wac_jobs", "br_k3", "min_to_branch_proxy"), on="h3")
    if county: c = c.filter(pl.col("county_fips") == county)
    if bbox:
        x0, y0, x1, y1 = map(float, bbox.split(","))
        c = c.filter(pl.col("lon").is_between(x0, x1) & pl.col("lat").is_between(y0, y1))
    if exclude: c = c.filter(~pl.col("h3").is_in(exclude.split(",")))
    if cert:  # bank-specific re-scoring: bank context and own-bank proximity substituted into the same pre-opening feature set
        c = rescore_for_bank(c, cert)
    c = c.sort(sort, descending=sort != "interval_log_ratio")
    return clean({"total": c.height, "items": c.slice(offset, limit).to_dicts(), "status": "forecast + modeled; H3 cells are analytical sites, not verified parcels",
                  "assumptions": "Generic entrant: median bank context of 2013-2026 de novo openings, full-service brick-and-mortar format."})


def rescore_for_bank(c, cert):
    import pickle
    from common import X
    s = st()
    bt = s.bank_table().filter(pl.col("cert") == cert)
    if not bt.height:
        raise HTTPException(404, "institution not present in 2026 SOD for this market")
    sc = pickle.load(open(MODELS / "scorer_new.pkl", "rb"))
    feat = s.cand_feat.filter(pl.col("h3").is_in(c["h3"].implode()))
    own = s.branches.filter((pl.col("year") == s.latest_year) & (pl.col("cert") == cert))
    near = set()
    for h in own["h3"]:
        near |= set(h3.grid_disk(h, 5))
    feat = feat.with_columns(pl.lit(float(np.log1p(bt["deposits_k"][0]))).alias("bank_mkt_dep_log"), pl.lit(float(bt["branches"][0])).alias("bank_mkt_branches"),
                             pl.lit(float(np.log1p(bt["bank_assets_k"][0]))).alias("bank_assets_log"),
                             pl.col("h3").is_in(list(near)).cast(pl.Float64).alias("own_k5"), pl.lit(3).alias("h"))
    p = sc["model"].predict(X(feat, sc["cols"], emb=sc["emb"]))
    w = sc["width"][3]
    r = feat.select("h3").with_columns(pl.Series("y3_k_bank", np.expm1(p)), pl.Series("y3_lo80_k_bank", np.expm1(p - w)), pl.Series("y3_hi80_k_bank", np.expm1(p + w)))
    return c.join(r, on="h3", how="left").with_columns(pl.col("y3_k_bank").alias("y3_k"))


class CandidateEval(BaseModel):
    focal_cert: int
    h3: str
    format: str = "traditional"


@app.post("/api/candidates/evaluate")
def candidate_eval(body: CandidateEval):
    if body.format not in FORMATS:
        raise HTTPException(400, "unknown format")
    try:
        r = twin.simulate_scenario({"focal_cert": body.focal_cert, "interventions": [{"type": "open", "h3": body.h3, "format": body.format}], "sensitivities": {"mc_draws": 0}})
    except ValueError as e:
        raise HTTPException(400, str(e))
    return clean({"h3": body.h3, "gross_k": r["allocation"]["gross_new_site_deposits_k"], "net_incremental_k": r["allocation"]["net_incremental_network_deposits_k"],
                  "same_bank_redistribution_k": r["allocation"]["same_bank_redistribution_k"], "npv_k": r["economics"]["incremental_npv_k"], "status": "modeled"})


@app.get("/api/market/{market_id}/summary")
def market_summary(market_id: str, cert: Optional[int] = None):
    if market_id != MARKET_ID:
        raise HTTPException(404, "market not available in this deployment")
    s = st()
    b = s.branches
    yearly = b.group_by("year").agg(pl.len().alias("branches"), pl.col("deposits_k").sum(), pl.col("cert").n_unique().alias("institutions")).sort("year")
    shares = b.group_by(["year", "cert"]).agg(pl.col("deposits_k").sum()).with_columns((pl.col("deposits_k") / pl.col("deposits_k").sum().over("year")).alias("sh"))
    hhi = shares.group_by("year").agg((pl.col("sh") ** 2).sum().mul(10000).alias("hhi")).sort("year")
    out = {"yearly": yearly.join(hhi, on="year").to_dicts(), "status": "observed (FDIC SOD); HHI computed on branch-booked deposits incl. booking offices",
           "top_banks": s.bank_table().head(15).to_dicts(), "sod_as_of": f"{s.latest_year}-06-30",
           "access": {"population": float(s.cells["population"].sum()), "pop_share_within_10min_proxy": float(s.cells.filter(pl.col("min_to_branch_proxy") <= 10)["population"].sum() / s.cells["population"].sum())},
           "forecast_total_next_year_k": float(s.forecasts.filter(pl.col("horizon") == 1)["forecast_k"].sum())}
    if cert:
        mine = b.filter(pl.col("cert") == cert).group_by("year").agg(pl.len().alias("branches"), pl.col("deposits_k").sum()).sort("year")
        out["institution"] = {"cert": cert, "yearly": mine.join(yearly.select("year", pl.col("deposits_k").alias("mkt")), on="year").with_columns((pl.col("deposits_k") / pl.col("mkt")).alias("share")).to_dicts()}
        f = s.forecasts.join(s.branches.filter((pl.col("year") == s.latest_year) & (pl.col("cert") == cert)).select("branch_id"), on="branch_id")
        out["institution"]["forecast"] = f.group_by("year").agg(pl.col("forecast_k").sum(), pl.col("lo80_k").sum(), pl.col("hi80_k").sum()).sort("year").to_dicts()
        out["institution"]["forecast_note"] = "sum of branch forecasts; summed interval bounds are conservative (not a joint interval)"
    return clean(out)


@app.get("/api/models")
def models():
    pre = json.loads((MODELS / "pretrain_report.json").read_text())
    cards = [
        {"id": "pretrain_encoder", "type": "self-supervised heterogeneous GNN (gated relation fusion)", "task": "64-d H3 res-9 embeddings",
         "training": "LODES 2012 features + OD 2012 graph", "metrics": {"heldout_commute_link_auc": pre["heldout_commute_link_auc"]}, "graph": pre["graph"]},
    ]
    for kind in ("sage", "hetero"):
        p = MODELS / f"metrics_gnn_{kind}.json"
        if p.exists():
            m = json.loads(p.read_text())
            cards.append({"id": f"gnn_{kind}", "type": "GraphSAGE (homogeneous)" if kind == "sage" else "Heterogeneous gated GNN (cells, branches, banks)",
                          "task": "existing-branch 1-5y market-relative change + new-branch ages 1-5", "training": m.get("training"), "graph_2021": m.get("graph_snapshot_2021"),
                          "relation_gates": m.get("relation_gates_mean_2021")})
    meta = json.loads((MODELS.parent / "serving" / "serving_meta.json").read_text())
    cards.append({"id": "serving", **meta})
    cards.append({"id": "huff", **json.loads((MODELS / "huff_params.json").read_text())["report"]})
    return clean({"cards": cards, "intended_use": "decision support research prototype; requires independent model review before commercial use"})


@app.get("/api/models/metrics")
def model_metrics():
    out = {"baselines": json.loads((MODELS / "metrics_baselines.json").read_text())}
    for kind in ("sage", "hetero"):
        p = MODELS / f"metrics_gnn_{kind}.json"
        if p.exists():
            out[f"gnn_{kind}"] = json.loads(p.read_text())
    out["split_definition"] = {"train": "labels <= 2020, excluding spatial holdout and buffer", "val": "labels in 2021 (early stopping, conformal calibration, model selection)",
                               "test_oot": "origin 2021 -> labels 2022-2026 (end-to-end; market growth = trailing 5y CAGR known at origin)",
                               "test_oot_oracle_market": "same, but with realized market growth (isolates branch-relative skill)",
                               "test_spatial": "branches in held-out H3 res-6 areas (20%, with 1-ring buffer excluded from training), origin 2021",
                               "new_branch_test": "de novo branches opened 2022-2026, pre-opening features only"}
    return clean(out)


@app.get("/api/data/sources")
def data_sources():
    s = st()
    return clean({"sources": s.sources, "quality_report": s.quality})


class Intervention(BaseModel):
    type: Literal["open", "close", "relocate", "resize", "competitor_entry"]
    h3: Optional[str] = None
    to_h3: Optional[str] = None
    branch_id: Optional[int] = None
    format: Optional[str] = None
    attract_mult: Optional[float] = Field(None, ge=0.1, le=5)


class Sens(BaseModel):
    demand_growth: float = Field(1.0, ge=0.5, le=2.0)
    beta: Optional[float] = Field(None, ge=0.01, le=1.0)
    competitor_mult: float = Field(1.0, ge=0.2, le=5.0)
    margin: float = Field(0.025, ge=0.0, le=0.1)
    discount_rate: float = Field(0.08, ge=0.0, le=0.3)
    horizon_years: int = Field(5, ge=1, le=10)
    cost_mult: float = Field(1.0, ge=0.2, le=5.0)
    mc_draws: int = Field(12, ge=0, le=24)
    seed: int = 7


class ScenarioIn(BaseModel):
    name: str = Field(..., max_length=120)
    focal_cert: int
    interventions: list[Intervention] = Field(default_factory=list, max_length=25)
    sensitivities: Sens = Field(default_factory=Sens)


@app.post("/api/scenarios")
def scenario_create(body: ScenarioIn):
    return clean(scenarios.create(body.name, body.model_dump()))


@app.get("/api/scenarios")
def scenario_list():
    return clean(scenarios.list_all())


@app.get("/api/scenarios/{sid}")
def scenario_get(sid: str, version: Optional[int] = None):
    s = scenarios.get(sid, version)
    if not s:
        raise HTTPException(404, "scenario not found")
    return clean(s)


@app.put("/api/scenarios/{sid}")
def scenario_update(sid: str, body: ScenarioIn):
    s = scenarios.update(sid, body.name, body.model_dump())
    if not s:
        raise HTTPException(404, "scenario not found")
    return clean(s)


@app.post("/api/scenarios/{sid}/duplicate")
def scenario_dup(sid: str):
    s = scenarios.duplicate(sid)
    if not s:
        raise HTTPException(404, "scenario not found")
    return clean(s)


@app.delete("/api/scenarios/{sid}")
def scenario_delete(sid: str):
    scenarios.delete(sid); return {"deleted": sid}


@app.post("/api/scenarios/reset")
def scenario_reset():
    scenarios.reset(); return {"reset": True, "workspace": "demo"}


@app.post("/api/scenarios/{sid}/simulate")
def scenario_simulate(sid: str):
    s = scenarios.get(sid)
    if not s:
        raise HTTPException(404, "scenario not found")
    try:
        r = twin.simulate_scenario(s["spec"])
    except ValueError as e:
        raise HTTPException(400, str(e))
    r = clean(r)
    scenarios.save_result(sid, s["version"], r)
    scenarios.audit("simulate", {"id": sid, "version": s["version"]})
    return {"scenario_id": sid, "version": s["version"], "result": r}


class OptIn(BaseModel):
    focal_cert: int
    counties: list[str] = Field(..., min_length=1, max_length=4)
    budget_k: float = Field(15000, ge=0, le=500000)
    objective: Literal["npv", "deposits", "coverage", "cost"] = "npv"
    formulation: Literal["choice", "capacitated"] = "choice"
    horizon_years: int = Field(5, ge=1, le=10)
    max_open: int = Field(5, ge=0, le=20)
    max_close: int = Field(3, ge=0, le=30)
    max_relocate: int = Field(1, ge=0, le=10)
    formats: list[str] = Field(default_factory=lambda: ["traditional", "small_format"])
    margin: float = Field(0.025, ge=0, le=0.1)
    discount_rate: float = Field(0.08, ge=0, le=0.3)
    closure_cost_k: float = Field(400, ge=0, le=20000)
    coverage_minutes: float = Field(10, ge=2, le=30)
    coverage_min_share: Optional[float] = Field(None, ge=0, le=1)
    min_separation_km: float = Field(1.0, ge=0, le=20)
    relocation_radius_km: float = Field(3.0, ge=0, le=20)
    locked_branch_ids: list[int] = Field(default_factory=list, max_length=200)
    excluded_cells: list[str] = Field(default_factory=list, max_length=500)
    force_open_cells: list[str] = Field(default_factory=list, max_length=10)
    n_candidates: int = Field(30, ge=5, le=60)
    beta: Optional[float] = Field(None, ge=0.01, le=1)
    demand_growth: float = Field(1.0, ge=0.5, le=2)
    competitor_mult: float = Field(1.0, ge=0.2, le=5)
    time_limit_s: float = Field(45, ge=5, le=90)

    @field_validator("counties")
    @classmethod
    def _c(cls, v):
        bad = [c for c in v if c not in COUNTIES]
        if bad:
            raise ValueError(f"unknown counties {bad}")
        return v

    @field_validator("formats")
    @classmethod
    def _f(cls, v):
        bad = [f for f in v if f not in FORMATS]
        if bad or not v:
            raise ValueError(f"formats must be a non-empty subset of {list(FORMATS)}")
        return v


@app.post("/api/optimization/run")
def opt_run(body: OptIn):
    try:
        j = jobs.submit(body.model_dump())
    except RuntimeError as e:
        raise HTTPException(429, str(e))
    scenarios.audit("optimization_submit", {"job": j["job_id"], "cert": body.focal_cert})
    return {"job_id": j["job_id"], "status": j["status"]}


@app.get("/api/optimization/jobs/{job_id}")
def opt_job(job_id: str):
    j = jobs.get(job_id)
    if not j:
        raise HTTPException(404, "job not found")
    el = (j.get("finished") or time.time()) - j.get("started", time.time())
    return clean({"job_id": job_id, "status": j["status"], "progress": j["progress"], "elapsed_s": el if j.get("started") else 0, "error": j["error"],
                  "time_limit_s": j["params"].get("time_limit_s")})


@app.get("/api/optimization/jobs/{job_id}/results")
def opt_results(job_id: str):
    j = jobs.get(job_id)
    if not j:
        raise HTTPException(404, "job not found")
    if j["result"] is None:
        raise HTTPException(409, f"job status {j['status']}")
    return clean(j["result"])


class AskIn(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    context: dict = Field(default_factory=dict)


@app.post("/api/assistant/query")
def assistant(body: AskIn):
    ctx = {k: body.context.get(k) for k in ("cert", "scenario_id", "h3", "counties") if k in body.context}
    try:
        return clean(copilot.answer(body.question, ctx) | {"engine": "deterministic query assistant (no LLM connected)"})
    except RuntimeError as e:
        raise HTTPException(429, str(e))
