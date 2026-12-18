"""Pipeline, model, simulator, optimizer and API tests. Run from repo root: pytest -q tests"""
import json, sys
from pathlib import Path
import numpy as np
import polars as pl
import h3
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in ("pipelines", "modeling", "modeling/spatial_interaction", "modeling/optimization", "modeling/baseline", "backend"):
    sys.path.insert(0, str(ROOT / p))
PROC = ROOT / "data" / "processed"; ART = ROOT / "artifacts"


def test_fdic_observations_real_and_units():
    b = pl.read_parquet(PROC / "branches.parquet")
    assert b["year"].min() == 2012 and b["year"].max() == 2026
    assert b.filter(pl.col("year") == 2026).height > 2000
    meta = json.loads((ROOT / "data/raw/fdic_sod.meta.json").read_text())
    assert "thousands" in meta["units"]["DEPSUMBR"] and meta["source"].startswith("https://api.fdic.gov")
    assert b.select(pl.struct("year", "branch_id").is_unique().all()).item()


def test_h3_cells_valid_res9_strings():
    c = pl.read_parquet(PROC / "cells.parquet")
    assert c["h3"].dtype == pl.Utf8
    sample = c["h3"].sample(500, seed=1).to_list()
    assert all(h3.is_valid_cell(x) and h3.get_resolution(x) == 9 for x in sample)
    assert all(h3.cell_to_parent(x, 7) == p for x, p in zip(c["h3"][:200], c["h3_r7"][:200]))


def test_acs_totals_preserved():
    q = json.loads((PROC / "quality_report.json").read_text())["acs_total_preservation"]
    for v in q.values():
        assert abs(v["source_bg_total"] - v["allocated_total"]) / v["source_bg_total"] < 1e-9


def test_no_future_information_in_features():
    ex = pl.read_parquet(PROC / "train_existing.parquet"); nw = pl.read_parquet(PROC / "train_new.parquet")
    assert (ex["lodes_year"] <= ex["origin"] - 3).all() and (ex["comp_year"] == ex["origin"]).all()
    # new branches: every feature comes from the year before opening, no deposit history columns
    assert (nw["comp_year"] == nw["open_year"] - 1).all() and (nw["lodes_year"] <= nw["open_year"] - 4).all()
    assert "dep_log_t" not in nw.columns
    # competition counts for a de novo branch at Y-1 cannot include the branch itself
    b = pl.read_parquet(PROC / "branches.parquet")
    first = dict(zip(b["branch_id"], b["first_year"]))
    assert all(first[i] == y for i, y in zip(nw["branch_id"], nw["open_year"]))


def test_trained_artifacts_and_real_metrics():
    assert (ART / "models/gnn_hetero.pt").exists() and (ART / "models/gnn_sage.pt").exists() and (ART / "models/pretrain_encoder.pt").exists()
    emb = np.load(ART / "embeddings/cell_emb_lodes2023.npy"); assert emb.shape[1] == 64 and np.isfinite(emb).all()
    m = json.loads((ART / "models/metrics_baselines.json").read_text())
    names = set(m["existing_branch"]) - {k for k in m["existing_branch"] if k.startswith("_")}
    assert {"glm", "glm_spatial_lag", "xgboost", "xgboost_graph_emb", "naive_persistence"} <= names
    w = {k: m["existing_branch"][k]["test_oot"]["overall"]["wape"] for k in names}
    assert len(set(round(v, 6) for v in w.values())) == len(w)  # methods are actually distinguished
    g = json.loads((ART / "models/metrics_gnn_hetero.json").read_text())
    assert g["existing_branch"]["test_oot"]["overall"]["n"] == m["existing_branch"]["xgboost"]["test_oot"]["overall"]["n"]


@pytest.fixture(scope="module")
def huff():
    from huff import HuffModel
    m = HuffModel.load(); return m, m.calibrated_network()


def test_demand_conservation_and_interventions_change_allocation(huff):
    from huff import compare, Network
    m, base = huff
    s = m.simulate(base); assert s["conservation_max_abs_err"] < 1e-6
    cert = int(base.fac.group_by("cert").len().sort("len", descending=True)["cert"][3])
    j = int(np.where(base.fac["cert"].to_numpy() == cert)[0][0])
    closed = Network(base.fac.with_columns(pl.when(pl.col("fid") == j).then(False).otherwise(pl.col("open")).alias("open")))
    r = compare(m, base, closed, cert)
    assert r["demand_conservation_max_abs_err"] < 1e-6
    assert r["per_facility"]["after"][j] == 0 and r["per_facility"]["before"][j] > 0
    assert r["net_incremental_network_deposits_k"] < 0  # closing a branch cannot add modeled deposits


def test_milp_choice_feasible_constraints_respected(huff):
    from milp import solve
    m, base = huff
    r = solve(m, base, {"focal_cert": 3603, "counties": ["17043"], "n_candidates": 15, "time_limit_s": 40, "max_open": 2, "max_close": 1, "budget_k": 4000})
    assert r["result_class"] in ("optimal", "feasible_time_limited")
    s = r["summary"]
    assert s["opened"] + s["relocated"] <= 2 and s["closed"] <= 1 and s["capex_k"] <= 4000 + 1e-6
    assert r["linearization_check"]["max_abs_t_error"] < 1e-6
    assert s["coverage_share_after"] >= r["coverage_requirement"] - 1e-6
    assert abs(r["post_evaluation"]["demand_conservation_max_abs_err"]) < 1e-6


def test_milp_infeasibility_reported_not_relaxed(huff):
    from milp import solve
    m, base = huff
    r = solve(m, base, {"focal_cert": 3603, "counties": ["17043"], "n_candidates": 10, "time_limit_s": 20, "max_open": 0, "max_close": 0, "coverage_min_share": 0.999})
    assert r["result_class"] == "infeasible" and r["diagnostics"]["constraints_not_relaxed"]


def test_api_core_endpoints():
    from fastapi.testclient import TestClient
    from app.main import app
    c = TestClient(app)
    assert c.get("/api/health").json()["status"] == "ok"
    assert c.get("/api/h3/8526630ffffffff").status_code == 400  # wrong resolution rejected
    assert c.get("/api/h3/layers?layer=bogus").status_code == 400
    assert c.post("/api/optimization/run", json={"focal_cert": 3603, "counties": ["99999"]}).status_code == 422
    lay = c.get("/api/h3/layers?layer=population&res=7").json(); assert lay["meta"]["status"] == "observed_allocated"
    s = c.post("/api/scenarios", json={"name": "t", "focal_cert": 3603, "interventions": [{"type": "open", "h3": "892664cdbdbffff", "format": "small_format"}], "sensitivities": {"mc_draws": 0}}).json()
    r = c.post(f"/api/scenarios/{s['id']}/simulate").json()["result"]
    assert r["allocation"]["gross_new_site_deposits_k"] > 0 and r["status"].startswith("modeled")
    a = c.post("/api/assistant/query", json={"question": "Which constraints bind?"}).json()
    assert "deterministic" in a["engine"]
