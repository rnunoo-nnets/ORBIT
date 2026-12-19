"""NEXUS Copilot: deterministic, data-grounded query assistant (no LLM is connected in this deployment).

It maps a question onto a fixed set of read-only backend capabilities (profiles, forecasts, solver runs with capped limits,
scenario comparisons, metrics, sources). It never executes arbitrary SQL/code and never saves or changes scenarios.
Every answer lists the tools it called and the artifacts its numbers come from.
"""
import re, json
import polars as pl
from .store import Store, MODELS, safe_float
from . import jobs

H3_RE = re.compile(r"\b8[0-9a-f]{14}\b")


def _money(k):
    if k is None:
        return "n/a"
    v = k * 1000
    return f"${v/1e9:,.2f}B" if abs(v) >= 1e9 else f"${v/1e6:,.1f}M"


def _find_bank(q, st, cert):
    if cert:
        return int(cert)
    bt = st.bank_table()
    ql = q.lower()
    stop = {"bank", "national", "association", "the", "of", "and", "trust", "company", "na", "n.a.", "&", "co"}
    for c, n in zip(bt["cert"], bt["bank_name"]):
        words = [w for w in re.split(r"[^a-z0-9.]+", n.lower().split(",")[0]) if w and w not in stop]
        if words and all(w in ql for w in words[:2]) and len(" ".join(words[:2])) > 3:
            return int(c)
    return None


def _budget(q):
    m = re.search(r"\$?\s*([\d.,]+)\s*(m|mm|million|k|thousand|b|billion)?", q.lower().split("budget", 1)[1]) if "budget" in q.lower() else None
    if not m:
        return None
    v = float(m.group(1).replace(",", "")); u = (m.group(2) or "").strip()
    return v * 1000 if u in ("m", "mm", "million") else v * 1e6 if u in ("b", "billion") else v if u in ("k", "thousand") else v / 1000


def _counties_for(st, cert):
    b = st.branches.filter((pl.col("year") == st.latest_year) & (pl.col("cert") == cert))
    top = b.group_by("county_fips").len().sort("len", descending=True)
    return top["county_fips"].head(2).to_list()


def answer(question: str, context: dict | None = None):
    st = Store.get(); context = context or {}
    q = question.strip()[:1000]
    ql = q.lower()
    tools, out = [], {}
    cert = _find_bank(q, st, context.get("cert"))
    cell = H3_RE.search(q)
    if cell or "why this cell" in ql or ("cell" in ql and context.get("h3")):
        h = cell.group(0) if cell else context.get("h3")
        tools.append("get_cell_profile")
        if h not in st.cell_pos:
            return {"answer": f"Cell {h} is not in the Chicago study area.", "tools": tools}
        row = st.cells.row(st.cell_pos[h], named=True)
        c = st.cand.filter(pl.col("h3") == h)
        lines = [f"Cell {h} (H3 res 9, {row['county_fips']}): population {row['population']:.0f} (ACS allocation), {row['wac_jobs']:.0f} jobs (LODES 2023), "
                 f"{int(row['br_k0'])} branches in cell, {row['br_k3']:.0f} within ~1 km; nearest-branch drive-minute proxy {row['min_to_branch_proxy']:.1f}."]
        if c.height:
            r = c.row(0, named=True)
            lines.append(f"Generic new-branch forecast (model {r['model']}): year 3 {_money(r['y3_k'])} (80% interval {_money(r['y3_lo80_k'])}-{_money(r['y3_hi80_k'])}). "
                         f"Modeled standalone Huff capture {_money(r['standalone_capture_k'])}. The two estimates come from different methods and are not added together.")
            if st.shap is not None:
                s = st.shap.filter(pl.col("h3") == h)
                if s.height:
                    tf = s["top_features"][0]
                    lines.append("Largest TreeSHAP contributions (log-deposit scale): " + "; ".join(f"{t['feature']}={t['value']:.2f} ({t['shap']:+.3f})" for t in tf)
                                 + f"; graph-embedding total {s['shap_graph_embedding_total'][0]:+.3f}. SHAP shows model attribution, not causal effect.")
                    tools.append("get_shap_explanation")
        else:
            lines.append("This cell is not candidate-eligible (no census block centroid or no residents/jobs), so no site forecast is produced.")
        return {"answer": " ".join(lines), "tools": tools, "data": {"h3": h}}
    m = re.search(r"branch\s+(?:id\s*)?#?(\d{3,7})", ql)
    if m:
        bid = int(m.group(1)); tools.append("get_branch_profile")
        b = st.branches.filter(pl.col("branch_id") == bid).sort("year")
        if not b.height:
            return {"answer": f"No FDIC branch {bid} in the study area.", "tools": tools}
        f = st.forecasts.filter(pl.col("branch_id") == bid).sort("year")
        last = b.row(-1, named=True)
        txt = (f"{last['branch_name']} ({last['bank_name']}), {last['address']}, {last['city']}: observed deposits {_money(last['deposits_k'])} at June 30 {last['year']} (FDIC SOD). ")
        if f.height:
            txt += "Forecast (" + f["model"][0] + "): " + ", ".join(f"{y}: {_money(v)}" for y, v in zip(f["year"], f["forecast_k"])) + \
                   f". Forecasts assume {f['assumed_market_growth'][0]*100:.1f}%/yr market growth (trailing 5-year CAGR)."
        return {"answer": txt, "tools": tools}
    if "constraint" in ql and ("bind" in ql or "bound" in ql):
        tools.append("get_latest_optimization")
        j = jobs.latest()
        if not j:
            return {"answer": "No optimization has been run in this session yet. Run one in NEXUS Optimize or ask e.g. 'Where should <bank> open five branches with a $15M budget?'", "tools": tools}
        r = j["result"]
        return {"answer": f"Latest run ({j['job_id']}, {r['result_class']}, HiGHS status '{r['solver']['status']}'): binding constraints = {', '.join(r.get('binding_constraints') or ['none'])}.",
                "tools": tools, "data": {"job_id": j["job_id"]}}
    if re.search(r"(\d+)\s*%\s*budget|budget\s*(reduction|cut)", ql):
        tools.append("rerun_latest_optimization")
        j = jobs.latest()
        if not j:
            return {"answer": "There is no earlier optimization to compare against; run one first.", "tools": tools}
        pct = re.search(r"(\d+)\s*%", ql); pct = float(pct.group(1)) / 100 if pct else 0.2
        from milp import solve
        p = {**j["params"], "budget_k": j["params"].get("budget_k", 15000) * (1 - pct), "time_limit_s": min(30, j["params"].get("time_limit_s", 30))}
        r2 = solve(st.huff, st.base, p)
        r1 = j["result"]
        def s(r):
            pe = r.get("post_evaluation") or {}
            return f"{r['result_class']}, opens {r.get('summary',{}).get('opened')}, closes {r.get('summary',{}).get('closed')}, net incremental {_money(pe.get('net_incremental_network_deposits_k'))}, NPV {_money(pe.get('incremental_npv_k'))}"
        return {"answer": f"Original budget {_money(j['params'].get('budget_k', 15000))}: {s(r1)}. With a {pct*100:.0f}% lower budget ({_money(p['budget_k'])}): {s(r2)}. "
                          f"Binding after the cut: {', '.join(r2.get('binding_constraints') or ['none'])}. Values are modeled scenario estimates.", "tools": tools}
    if "open" in ql and ("branch" in ql or "branches" in ql) and ("where" in ql or "budget" in ql):
        tools.append("run_optimization (capped: 30 s, 25 candidates)")
        if not cert:
            return {"answer": "Which institution? Select a bank in the header or name it in the question (e.g. 'Old Second').", "tools": tools}
        n = re.search(r"open\s+(\w+)", ql)
        words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
        nopen = int(n.group(1)) if n and n.group(1).isdigit() else words.get(n.group(1), 5) if n else 5
        budget = _budget(q) or 15000.0
        p = {"focal_cert": cert, "counties": context.get("counties") or _counties_for(st, cert), "max_open": nopen, "max_close": 0, "max_relocate": 0,
             "budget_k": budget, "time_limit_s": 30, "n_candidates": 25}
        job = jobs.submit(p)
        return {"answer": f"Started optimization job {job['job_id']} for cert {cert} in counties {', '.join(p['counties'])}: up to {nopen} openings, budget {_money(budget)}, no closures, "
                          "choice-based MILP (HiGHS). Open NEXUS Optimize or ask 'which constraints bind' once it finishes.", "tools": tools, "data": {"job_id": job["job_id"]}}
    if "cannibal" in ql:
        tools.append("get_scenario_result")
        from .scenarios import latest_result
        r = latest_result(context.get("scenario_id"))
        if not r:
            return {"answer": "Simulate a scenario in NEXUS Twin first; I report cannibalization from its modeled allocation.", "tools": tools}
        ch = [c for c in r["focal_branch_changes"] if c["change_k"] < 0 and not c["closed"]][:5]
        a = r["allocation"]
        txt = (f"Modeled same-bank redistribution {_money(a['same_bank_redistribution_k'])}; gross proposed-site deposits {_money(a['gross_new_site_deposits_k'])}; "
               f"net incremental {_money(a['net_incremental_network_deposits_k'])}. Most affected own branches: " +
               (", ".join(f"#{c['branch_id']} ({_money(c['change_k'])})" for c in ch) or "none above $1k") +
               ". This is a hypothetical Huff allocation; SOD data cannot identify customers or causal cannibalization.")
        return {"answer": txt, "tools": tools}
    if any(w in ql for w in ("accuracy", "metric", "model", "validation", "wape")):
        tools.append("get_model_metrics")
        mb = json.loads((MODELS / "metrics_baselines.json").read_text())
        e = mb["existing_branch"]
        rows = [f"{k}: WAPE {v['test_oot']['overall']['wape']:.3f}" for k, v in e.items() if not k.startswith("_")]
        for kind in ("sage", "hetero"):
            p = MODELS / f"metrics_gnn_{kind}.json"
            if p.exists():
                g = json.loads(p.read_text())["existing_branch"]["test_oot"]["overall"]["wape"]
                rows.append(f"gnn_{kind}: WAPE {g:.3f}")
        return {"answer": "Out-of-time test (origin 2021, labels 2022-2026, existing branches, end-to-end with trailing market growth): " + "; ".join(rows)
                + ". See NEXUS Monitor for horizons, spatial holdout, coverage and ablations.", "tools": tools}
    if any(w in ql for w in ("source", "data", "vintage", "fdic", "census")):
        tools.append("list_data_sources")
        return {"answer": "Sources: " + "; ".join(f"{s['name']} ({s['vintage']})" for s in st.sources), "tools": tools}
    return {"answer": "I can answer with NEXUS data about: a cell (paste an H3 id), a branch ('branch 12345'), where a bank should open N branches within a budget, "
                      "cannibalization in the latest Twin scenario, the effect of a budget cut on the latest optimization, binding constraints, model metrics and data sources.",
            "tools": tools}
