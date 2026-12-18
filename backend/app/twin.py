"""ORBIT Twin: scenario networks, Huff re-allocation, economics, seeded Monte Carlo, and comparisons."""
import math
import numpy as np
import polars as pl
from sklearn.neighbors import BallTree
from .store import Store, safe_float
from huff import Network, FORMATS, compare, to_rad, MIN_PER_KM, R_EARTH  # noqa: E402
from milp import annuity, RAMP  # noqa: E402

DEFAULT_SENS = {"demand_growth": 1.0, "beta": None, "competitor_mult": 1.0, "margin": 0.025, "discount_rate": 0.08, "horizon_years": 5,
                "cost_mult": 1.0, "closure_cost_k": 400.0, "opex_existing_k": 900.0, "mc_draws": 12, "seed": 7, "access_minutes": 10.0}


def build_network(st: Store, focal_cert: int, interventions: list):
    f = st.base.fac
    focal = f.filter(pl.col("cert") == focal_cert)
    medA = float(focal["attract"].median()) if focal.height else 1.0
    bank_name = focal["bank_name"][0] if focal.height else f"Institution {focal_cert}"
    glob = float(f["attract"].median())
    close, adds, resize, applied = set(), [], {}, []
    for k, iv in enumerate(interventions):
        t = iv["type"]
        if t in ("close", "relocate"):
            bid = int(iv["branch_id"])
            if bid not in set(f["branch_id"].to_list()):
                raise ValueError(f"branch {bid} not in 2026 network")
            close.add(bid)
        if t in ("open", "relocate", "competitor_entry"):
            cell = iv.get("to_h3") if t == "relocate" else iv.get("h3")
            if cell not in st.cell_pos:
                raise ValueError(f"cell {cell} not in study area")
            row = st.cells.row(st.cell_pos[cell], named=True)
            fmt = iv.get("format") or "traditional"
            if fmt not in FORMATS:
                raise ValueError(f"unknown format {fmt}")
            if t == "relocate":
                old = f.filter(pl.col("branch_id") == int(iv["branch_id"]))
                A = float(old["attract"][0]) if old.height else medA
            else:
                A = medA if t != "competitor_entry" else glob * float(iv.get("attract_mult", 1.0))
            adds.append({"cert": focal_cert if t != "competitor_entry" else -1, "bank_name": bank_name if t != "competitor_entry" else "Hypothetical competitor",
                         "h3": cell, "lat": row["lat"], "lon": row["lon"], "attract": A, "fmt_mult": FORMATS[fmt]["attract"] if t != "competitor_entry" else 1.0,
                         "kind": "proposed" if t != "competitor_entry" else "competitor_entry", "format": fmt, "src": k})
        if t == "resize":
            bid = int(iv["branch_id"]); fmt = iv.get("format")
            resize[bid] = float(iv.get("attract_mult") or FORMATS.get(fmt, {"attract": 1.0})["attract"])
        applied.append(t)
    f2 = f.with_columns(pl.when(pl.col("branch_id").is_in(list(close))).then(False).otherwise(pl.col("open")).alias("open"))
    if resize:
        f2 = f2.with_columns(pl.col("branch_id").replace_strict(resize, default=None).fill_null(pl.col("fmt_mult")).alias("fmt_mult"))
    if adds:
        add = pl.DataFrame({"fid": list(range(f.height, f.height + len(adds))), "branch_id": [-(i + 1) for i in range(len(adds))],
                            "cert": [a["cert"] for a in adds], "bank_name": [a["bank_name"] for a in adds], "h3": [a["h3"] for a in adds],
                            "lat": [a["lat"] for a in adds], "lon": [a["lon"] for a in adds], "deposits_k": [0.0] * len(adds),
                            "flag_booking_outlier": [False] * len(adds), "attract": [a["attract"] for a in adds], "fmt_mult": [a["fmt_mult"] for a in adds],
                            "open": [True] * len(adds), "kind": [a["kind"] for a in adds], "format": [a["format"] for a in adds]})
        f2 = pl.concat([f2, add.select(f2.columns).cast(f2.schema)])
    return Network(f2), adds, close, resize


def access(st: Store, net: Network, cert: int, minutes: float):
    f = net.fac.filter(pl.col("open"))
    pop = st.cells["population"].to_numpy(); lat, lon = st.cells["lat"].to_numpy(), st.cells["lon"].to_numpy()
    r = (minutes / MIN_PER_KM) / R_EARTH
    out = {}
    for name, sub in (("focal", f.filter(pl.col("cert") == cert)), ("any", f)):
        if sub.height == 0:
            out[name] = 0.0; continue
        bt = BallTree(to_rad(sub["lat"].to_numpy(), sub["lon"].to_numpy()), metric="haversine")
        d, _ = bt.query(to_rad(lat, lon), k=1)
        cov = d[:, 0] <= r
        out[name] = float(pop[cov].sum() / pop.sum())
    return {"focal_pop_share_within": out["focal"], "any_branch_pop_share_within": out["any"], "population_without_branch_within": float((1 - out["any"]) * pop.sum()),
            "minutes_proxy": minutes}


def economics(res, adds, close, s):
    AF = annuity(s["discount_rate"], s["horizon_years"]); AFn = annuity(s["discount_rate"], s["horizon_years"], (RAMP + [1.0] * 20)[:s["horizon_years"]])
    focal_adds = [a for a in adds if a["kind"] == "proposed"]
    capex = sum(FORMATS[a["format"]]["capex_k"] for a in focal_adds) * s["cost_mult"]
    opex_new = sum(FORMATS[a["format"]]["opex_k"] for a in focal_adds) * s["cost_mult"]
    n_reloc = sum(1 for a in focal_adds if False)
    closure = len(close) * s["closure_cost_k"]
    opex_saved = len(close) * s["opex_existing_k"]
    contrib = s["margin"] * (AFn * res["gross_new_site_deposits_k"] + AF * res["same_bank_redistribution_k"])
    npv = contrib - capex - AF * opex_new - closure + AF * opex_saved
    return {"capex_k": capex, "annual_opex_new_k": opex_new, "closure_costs_k": closure, "annual_opex_saved_k": opex_saved,
            "pv_contribution_k": contrib, "incremental_npv_k": npv, "annuity_factor": AF, "annuity_factor_new_ramped": AFn,
            "label": "scenario estimate from ASSUMED margin, costs and ramp; not actual profitability"}


def simulate_scenario(spec: dict):
    st = Store.get()
    s = {**DEFAULT_SENS, **(spec.get("sensitivities") or {})}
    s["mc_draws"] = int(min(max(s["mc_draws"], 0), 24))
    cert = int(spec["focal_cert"])
    net, adds, close, resize = build_network(st, cert, spec.get("interventions") or [])
    kw = dict(demand_growth=s["demand_growth"], beta=s["beta"], competitor_mult=s["competitor_mult"])
    res = compare(st.huff, st.base, net, cert, **kw)
    per = res.pop("per_facility")
    n0 = st.base.fac.height
    focal_mask = (st.base.fac["cert"] == cert).to_numpy()
    before, after = per["before"], per["after"]
    canni = []
    for j in np.where(focal_mask)[0]:
        d = after[j] - before[j]
        if abs(d) > 1:
            canni.append({"branch_id": int(st.base.fac["branch_id"][int(j)]), "before_k": float(before[j]), "after_k": float(after[j]), "change_k": float(d),
                          "closed": bool(not net.fac["open"][int(j)])})
    canni.sort(key=lambda r: r["change_k"])
    proposed = [{"h3": a["h3"], "format": a["format"], "kind": a["kind"], "modeled_deposits_k": float(after[n0 + i])} for i, a in enumerate(adds)]
    eco = economics(res, adds, close, s)
    acc0, acc1 = access(st, st.base, cert, s["access_minutes"]), access(st, net, cert, s["access_minutes"])
    # seeded Monte Carlo over ASSUMED scenario distributions (not empirically calibrated forecast uncertainty)
    mc = None
    if s["mc_draws"]:
        rng = np.random.default_rng(int(s["seed"]))
        b0 = s["beta"] or st.huff.params["beta"]
        draws = []
        for _ in range(s["mc_draws"]):
            dg = s["demand_growth"] * rng.normal(1.0, 0.03); be = b0 * rng.uniform(0.8, 1.2); cm = max(0.1, s["competitor_mult"] * rng.normal(1.0, 0.1))
            mg = s["margin"] * rng.uniform(0.8, 1.2); cmult = s["cost_mult"] * rng.uniform(0.9, 1.2)
            r = compare(st.huff, st.base, net, cert, demand_growth=dg, beta=be, competitor_mult=cm)
            e = economics(r, adds, close, {**s, "margin": mg, "cost_mult": cmult})
            draws.append((r["net_incremental_network_deposits_k"], e["incremental_npv_k"]))
        arr = np.array(draws)
        mc = {"draws": s["mc_draws"], "seed": s["seed"], "distributions": {"demand_growth": "Normal(x, 3%)", "beta": "Uniform(0.8,1.2)x", "competitor_mult": "Normal(x,10%)",
                                                                          "margin": "Uniform(0.8,1.2)x", "cost_mult": "Uniform(0.9,1.2)x"},
              "net_incremental_deposits_k": {q: float(np.quantile(arr[:, 0], v)) for q, v in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))},
              "incremental_npv_k": {q: float(np.quantile(arr[:, 1], v)) for q, v in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))},
              "label": "assumed scenario distributions, not calibrated forecast uncertainty"}
    return {"focal_cert": cert, "allocation": res, "economics": eco, "access_before": acc0, "access_after": acc1, "proposed_sites": proposed,
            "focal_branch_changes": canni[:50], "monte_carlo": mc, "sensitivities": s,
            "interventions_applied": len(spec.get("interventions") or []), "status": "modeled / simulated"}
