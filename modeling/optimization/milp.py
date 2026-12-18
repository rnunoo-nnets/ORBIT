"""Network optimization MILPs solved with HiGHS (highspy).

Formulation "choice" (default, exact linearization of a normalized Huff choice model, spec 11.5):
  t_i = 1/(c_i + sum_j a_ij o_j),  w_ij = o_j t_i  (o_j = open indicator of facility alternative j)
  c_i t_i + sum_j a_ij w_ij = 1
  L_i o_j <= w_ij <= U_i o_j,  t_i - U_i(1-o_j) <= w_ij <= t_i - L_i(1-o_j),  L_i = 1/(c_i + sum_j a_ij), U_i = 1/c_i
  modeled focal deposits Q_j = sum_i D_i a_ij w_ij
Formulation "capacitated" (spec 11.4): sum_j q_ij + u_i = D_i, q_ij <= D_i pbar_ij o_j, sum_i q_ij <= C_j o_j (planning approximation).

Objective (default): incremental 5-year scenario NPV versus the unchanged baseline network =
  margin * sum_j AF_j Q_j - sum(capex + AF*opex)_new - closure costs + AF*opex savings of closures - baseline contribution.
Deposits are balances; contribution uses an ASSUMED net deposit margin. Results are scenario estimates, not profitability.
Demand is aggregated to H3 res-8 for the solver; every solution is post-evaluated on the res-9 Huff simulator.
"""
import sys, time, math
from pathlib import Path
import numpy as np
import polars as pl
import scipy.sparse as sp
import highspy
import h3

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "spatial_interaction"))
from huff import HuffModel, Network, FORMATS, MIN_PER_KM, R_EARTH, to_rad, compare  # noqa: E402
from sklearn.neighbors import BallTree  # noqa: E402

RAMP = [0.55, 0.75, 0.88, 0.95, 1.0]  # assumed new-branch maturity ramp (share of steady-state modeled deposits), years 1-5

DEFAULTS = dict(focal_cert=None, counties=None, budget_k=15000.0, max_open=5, max_close=3, max_relocate=1, formats=["traditional", "small_format"],
                objective="npv", horizon_years=5, margin=0.025, discount_rate=0.08, closure_cost_k=400.0, relocation_radius_km=3.0,
                coverage_minutes=10.0, coverage_min_share=None, min_separation_km=1.0, locked_branch_ids=[], excluded_cells=[],
                n_candidates=40, edge_minutes=20.0, demand_res=None, beta=None, demand_growth=1.0, competitor_mult=1.0, formulation="choice",
                time_limit_s=60.0, mip_gap=0.005, force_open_cells=[], opex_existing_k=900.0)


def annuity(r, H, ramp=None):
    return sum((ramp[y] if ramp else 1.0) / (1 + r) ** (y + 1) for y in range(H))


class LPBuilder:
    def __init__(self):
        self.lb, self.ub, self.cost, self.integ, self.names = [], [], [], [], []
        self.rows, self.cols, self.vals, self.rlb, self.rub, self.rnames = [], [], [], [], [], []
        self.nr = 0

    def var(self, n, lb=0.0, ub=math.inf, cost=0.0, integer=False, name="v"):
        start = len(self.lb)
        self.lb += list(np.broadcast_to(lb, n)); self.ub += list(np.broadcast_to(ub, n)); self.cost += list(np.broadcast_to(cost, n))
        self.integ += [1 if integer else 0] * n; self.names += [name] * n
        return np.arange(start, start + n)

    def row(self, idx, coef, lo=-math.inf, hi=math.inf, name="r"):
        r = self.nr; self.nr += 1
        self.rows += [r] * len(idx); self.cols += list(idx); self.vals += list(coef); self.rlb.append(lo); self.rub.append(hi); self.rnames.append(name)
        return r

    def rows_bulk(self, R, C, V, lo, hi, name):
        """R are local row ids 0..m-1."""
        m = len(lo)
        self.rows += list(np.asarray(R) + self.nr); self.cols += list(C); self.vals += list(V)
        self.rlb += list(lo); self.rub += list(hi); self.rnames += [name] * m
        first = self.nr; self.nr += m
        return np.arange(first, first + m)

    def solve(self, sense_max=True, time_limit=60.0, gap=0.005, start=None):
        h = highspy.Highs(); h.setOptionValue("output_flag", False)
        h.setOptionValue("time_limit", float(time_limit)); h.setOptionValue("mip_rel_gap", float(gap)); h.setOptionValue("threads", 2)
        lp = highspy.HighsLp()
        n = len(self.lb)
        lp.num_col_, lp.num_row_ = n, self.nr
        lp.col_cost_ = np.array(self.cost, dtype=float); lp.col_lower_ = np.array(self.lb, dtype=float); lp.col_upper_ = np.array(self.ub, dtype=float)
        lp.row_lower_ = np.array(self.rlb, dtype=float); lp.row_upper_ = np.array(self.rub, dtype=float)
        A = sp.csc_matrix((self.vals, (self.rows, self.cols)), shape=(self.nr, n))
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
        lp.integrality_ = [highspy.HighsVarType.kInteger if i else highspy.HighsVarType.kContinuous for i in self.integ]
        lp.sense_ = highspy.ObjSense.kMaximize if sense_max else highspy.ObjSense.kMinimize
        h.passModel(lp)
        if start is not None:
            hs = highspy.HighsSolution(); hs.col_value = list(map(float, start)); hs.value_valid = True
            h.setSolution(hs)
        t0 = time.time(); h.run(); secs = time.time() - t0
        status = h.modelStatusToString(h.getModelStatus())
        info = h.getInfo()
        sol = h.getSolution()
        has = info.primal_solution_status >= 2
        x = np.array(sol.col_value) if has else None
        rv = np.array(sol.row_value) if has else None
        return {"status": status, "seconds": round(secs, 3), "x": x, "row_value": rv, "objective": info.objective_function_value if has else None,
                "mip_gap": info.mip_gap if has else None, "dual_bound": info.mip_dual_bound, "nodes": info.mip_node_count,
                "n_vars": n, "n_rows": self.nr, "n_int": int(sum(self.integ))}


def build_problem(huff: HuffModel, base: Network, p: dict, progress=lambda m: None):
    """Aggregate demand to res-8 points inside scope; compute attractiveness/edges for focal facilities and candidates."""
    cells = huff.cells
    scope = cells["county_fips"].is_in(p["counties"]).to_numpy() if p["counties"] else np.ones(cells.height, bool)
    D9 = huff.base_index * huff.scale * p["demand_growth"]
    pop9 = cells["population"].to_numpy()
    key = cells["h3_r8"] if p["demand_res"] == 8 else cells["h3"].map_elements(lambda c: h3.cell_to_parent(c, p["demand_res"]), return_dtype=pl.Utf8)
    agg = pl.DataFrame({"r8": key, "D": D9, "pop": pop9, "lat": huff.lat, "lon": huff.lon, "in": scope}).filter(pl.col("in"))
    agg = agg.group_by("r8").agg(pl.col("D").sum(), pl.col("pop").sum(), ((pl.col("lat") * (pl.col("D") + 1e-6)).sum() / (pl.col("D") + 1e-6).sum()).alias("lat"),
                                 ((pl.col("lon") * (pl.col("D") + 1e-6)).sum() / (pl.col("D") + 1e-6).sum()).alias("lon")).filter(pl.col("D") > 0).sort("r8")
    Di, Pi, lat_i, lon_i = agg["D"].to_numpy(), agg["pop"].to_numpy(), agg["lat"].to_numpy(), agg["lon"].to_numpy()
    beta = p["beta"] or huff.params["beta"]
    f = base.fac
    cert = f["cert"].to_numpy(); foc = cert == p["focal_cert"]
    A_all = f["attract"].to_numpy() * np.where(foc, 1.0, p["competitor_mult"])
    tree_i = BallTree(to_rad(lat_i, lon_i), metric="haversine")
    rad = p["edge_minutes"] / MIN_PER_KM / R_EARTH
    # competitor + outside attractiveness c_i at res-8 demand points (fixed)
    comp_idx = np.where(~foc & f["open"].to_numpy())[0]
    ind, dist = tree_i.query_radius(to_rad(f["lat"].to_numpy()[comp_idx], f["lon"].to_numpy()[comp_idx]), r=rad, return_distance=True)
    c_i = np.full(len(Di), huff.c0)
    for k, (ii, dd) in enumerate(zip(ind, dist)):
        np.add.at(c_i, ii, A_all[comp_idx[k]] * np.exp(-beta * dd * R_EARTH * MIN_PER_KM))
    # focal existing facilities
    foc_idx = np.where(foc & f["open"].to_numpy())[0]
    in_scope_cells = set(cells.filter(pl.Series(scope))["h3"].to_list())
    foc_idx = np.array([j for j in foc_idx if f["h3"][int(j)] in in_scope_cells], dtype=int)
    focal_A_med = float(np.median(f["attract"].to_numpy()[foc])) if foc.any() else 1.0
    # candidates: best eligible res-9 cell per res-8 parent in scope, screened by standalone modeled capture with focal brand
    elig = pl.read_parquet(HERE.parents[2] / "data" / "processed" / "cells.parquet").filter(pl.col("candidate_eligible")).select("h3", "h3_r8", "lat", "lon")
    elig = elig.filter(pl.col("h3").is_in(list(in_scope_cells)) & ~pl.col("h3").is_in(p["excluded_cells"]))
    dens = pl.DataFrame({"h3": cells["h3"], "D": D9})
    elig = elig.join(dens, on="h3").sort("D", descending=True).group_by("h3_r8").first()
    # exclude sites within min separation of existing focal branches (they are relocation targets only if within relocation radius)
    cl_lat, cl_lon = elig["lat"].to_numpy(), elig["lon"].to_numpy()
    ind_c, dist_c = tree_i.query_radius(to_rad(cl_lat, cl_lon), r=rad, return_distance=True)
    trav = [d * R_EARTH * MIN_PER_KM for d in dist_c]
    cap_std = np.array([(Di[ii] * (focal_A_med * np.exp(-beta * tt)) / (c_i[ii] + focal_A_med * np.exp(-beta * tt))).sum() for ii, tt in zip(ind_c, trav)])
    order = np.argsort(-cap_std)
    keep = []
    flat, flon = f["lat"].to_numpy()[foc_idx], f["lon"].to_numpy()[foc_idx]
    for k in order:
        if len(keep) >= p["n_candidates"]:
            break
        dk = haversine(cl_lat[k], cl_lon[k], flat, flon) if len(flat) else np.array([99.0])
        if dk.min() < p["min_separation_km"] * 0.999 and dk.min() > p["relocation_radius_km"]:
            continue
        if any(haversine(cl_lat[k], cl_lon[k], cl_lat[j], cl_lon[j]) < p["min_separation_km"] for j in keep):
            continue
        keep.append(k)
    for c in p["force_open_cells"]:
        hits = np.where(elig["h3"].to_numpy() == c)[0]
        if len(hits) and hits[0] not in keep:
            keep.append(int(hits[0]))
    cand = elig[keep].with_columns(pl.Series("standalone_capture_k", cap_std[keep]))
    progress(f"screened {len(cand)} candidate cells from {elig.height} eligible res-8 sites")
    # facility alternatives: existing focal (one alternative each) + candidate x format
    alts = []
    for j in foc_idx:
        alts.append({"type": "existing", "fid": int(j), "branch_id": int(f["branch_id"][int(j)]), "h3": f["h3"][int(j)], "lat": float(f["lat"][int(j)]),
                     "lon": float(f["lon"][int(j)]), "A": float(f["attract"][int(j)]), "format": "existing",
                     "capacity_k": max(float(f["deposits_k"][int(j)]) * 1.5, 50000.0), "capex_k": 0.0, "opex_k": p["opex_existing_k"]})
    for k in range(cand.height):
        for fm in p["formats"]:
            F = FORMATS[fm]
            alts.append({"type": "candidate", "cand": k, "h3": cand["h3"][k], "lat": float(cand["lat"][k]), "lon": float(cand["lon"][k]),
                         "A": focal_A_med * F["attract"], "format": fm, "capacity_k": F["capacity_k"], "capex_k": F["capex_k"], "opex_k": F["opex_k"]})
    alat = np.array([a["lat"] for a in alts]); alon = np.array([a["lon"] for a in alts]); aA = np.array([a["A"] for a in alts])
    ind_a, dist_a = tree_i.query_radius(to_rad(alat, alon), r=rad, return_distance=True) if len(alts) else ([], [])
    E_i = np.concatenate(ind_a) if len(alts) else np.zeros(0, int)
    E_j = np.concatenate([np.full(len(x), j) for j, x in enumerate(ind_a)]) if len(alts) else np.zeros(0, int)
    E_a = np.concatenate([aA[j] * np.exp(-beta * d * R_EARTH * MIN_PER_KM) for j, d in enumerate(dist_a)]) if len(alts) else np.zeros(0)
    trav_e = np.concatenate([d * R_EARTH * MIN_PER_KM for d in dist_a]) if len(alts) else np.zeros(0)
    # cell-level demand-weighted coverage neighborhoods
    return {"Di": Di, "Pi": Pi, "c_i": c_i, "lat_i": lat_i, "lon_i": lon_i, "r8": agg["r8"].to_list(), "alts": alts, "E_i": E_i, "E_j": E_j, "E_a": E_a,
            "E_t": trav_e, "cand": cand, "focal_A_med": focal_A_med, "beta": beta, "foc_idx": foc_idx}


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, np.asarray(lat2), np.asarray(lon2)))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


def huff_path():
    return HERE.parents[2] / "artifacts" / "models" / "huff_params.json"


def solve(huff: HuffModel, base: Network, params: dict, progress=lambda m: None):
    p = {**DEFAULTS, **params}
    if p["demand_res"] is None:
        p["demand_res"] = 7 if p["formulation"] == "choice" else 8
    t_start = time.time()
    if p["focal_cert"] is None:
        raise ValueError("focal_cert required")
    prob = build_problem(huff, base, p, progress)
    Di, Pi, c_i, alts = prob["Di"], prob["Pi"], prob["c_i"], prob["alts"]
    E_i, E_j, E_a, E_t = prob["E_i"], prob["E_j"], prob["E_a"], prob["E_t"]
    nI, nJ, nE = len(Di), len(alts), len(E_i)
    AF = annuity(p["discount_rate"], p["horizon_years"]); AFn = annuity(p["discount_rate"], p["horizon_years"], RAMP[:p["horizon_years"]] + [1.0] * max(0, p["horizon_years"] - 5))
    is_new = np.array([a["type"] == "candidate" for a in alts]); af_j = np.where(is_new, AFn, AF)
    B = LPBuilder()
    obj_w = p["objective"]
    # open/retain binaries
    o = B.var(nJ, 0, 1, integer=True, name="o")
    for j, a in enumerate(alts):
        if a["type"] == "existing" and a["branch_id"] in p["locked_branch_ids"]:
            B.lb[o[j]] = 1.0
        if a["type"] == "candidate" and a["h3"] in p["force_open_cells"]:
            pass
    # objective coefficients on binaries (costs)
    for j, a in enumerate(alts):
        if obj_w in ("npv", "cost"):
            if a["type"] == "candidate":
                B.cost[o[j]] += -(a["capex_k"] + AF * a["opex_k"])
            else:  # retaining keeps opex; closing saves opex but costs closure_cost -> coefficient on retain = -(AF*opex) + closure_cost
                B.cost[o[j]] += -(AF * a["opex_k"]) + p["closure_cost_k"]
    rows_info = {}
    if p["formulation"] == "choice":
        L = 1.0 / (c_i + np.bincount(E_i, weights=E_a, minlength=nI)); U = 1.0 / c_i
        t = B.var(nI, L, U, name="t")
        w = B.var(nE, 0.0, U[E_i], name="w")
        # normalization rows: c_i t_i + sum_j a_ij w_ij = 1
        R = np.r_[np.arange(nI), E_i]; C = np.r_[t, w]; V = np.r_[c_i, E_a]
        B.rows_bulk(R, C, V, np.ones(nI), np.ones(nI), "norm")
        # McCormick (exact for binary o): w <= U o ; w >= L o ; w <= t - L(1-o) ; w >= t - U(1-o)
        k = np.arange(nE)
        B.rows_bulk(np.r_[k, k], np.r_[w, o[E_j]], np.r_[np.ones(nE), -U[E_i]], np.full(nE, -np.inf), np.zeros(nE), "w_le_Uo")
        B.rows_bulk(np.r_[k, k], np.r_[w, o[E_j]], np.r_[np.ones(nE), -L[E_i]], np.zeros(nE), np.full(nE, np.inf), "w_ge_Lo")
        B.rows_bulk(np.r_[k, k, k], np.r_[w, t[E_i], o[E_j]], np.r_[np.ones(nE), -np.ones(nE), -L[E_i]], np.full(nE, -np.inf), -L[E_i], "w_le_t")
        B.rows_bulk(np.r_[k, k, k], np.r_[w, t[E_i], o[E_j]], np.r_[np.ones(nE), -np.ones(nE), -U[E_i]], -U[E_i], np.full(nE, np.inf), "w_ge_t")
        dep_coef = Di[E_i] * E_a  # Q_j = sum dep_coef * w
        if obj_w == "npv":
            for e, (vi, cf) in enumerate(zip(w, dep_coef * p["margin"] * af_j[E_j])):
                B.cost[vi] += cf
        elif obj_w == "deposits":
            for vi, cf in zip(w, dep_coef):
                B.cost[vi] += cf
        # capacity: sum_i D_i a_ij w_ij <= cap_j o_j
        cap = np.array([a["capacity_k"] for a in alts])
        rows_info["capacity"] = B.rows_bulk(np.r_[E_j, np.arange(nJ)], np.r_[w, o], np.r_[dep_coef, -cap], np.full(nJ, -np.inf), np.zeros(nJ), "capacity")
        flow_vars, flow_coef = w, dep_coef
    else:
        # capacitated planning approximation: q_ij <= D_i pbar_ij o_j with pbar the standalone capture probability
        q = B.var(nE, 0.0, math.inf, name="q"); u = B.var(nI, 0.0, math.inf, name="u")
        pbar = E_a / (c_i[E_i] + E_a)
        B.rows_bulk(np.r_[E_i, np.arange(nI)], np.r_[q, u], np.ones(nE + nI), Di, Di, "conserve")
        k = np.arange(nE)
        B.rows_bulk(np.r_[k, k], np.r_[q, o[E_j]], np.r_[np.ones(nE), -Di[E_i] * pbar], np.full(nE, -np.inf), np.zeros(nE), "q_le_pbar")
        # competition bound: total focal share in a cell cannot exceed share with all alternatives open
        cap = np.array([a["capacity_k"] for a in alts])
        rows_info["capacity"] = B.rows_bulk(np.r_[E_j, np.arange(nJ)], np.r_[q, o], np.r_[np.ones(nE), -cap], np.full(nJ, -np.inf), np.zeros(nJ), "capacity")
        allp = np.bincount(E_i, weights=E_a, minlength=nI); share_max = allp / (c_i + allp)
        B.rows_bulk(E_i, q, np.ones(nE), np.full(nI, -np.inf), Di * share_max, "market_share_bound")
        if obj_w == "npv":
            for vi, j in zip(q, E_j):
                B.cost[vi] += p["margin"] * af_j[j]
        elif obj_w == "deposits":
            for vi in q:
                B.cost[vi] += 1.0
        flow_vars, flow_coef = q, np.ones(nE)
    # one format per candidate cell, cardinalities, budget
    cand_alts = {}
    for j, a in enumerate(alts):
        if a["type"] == "candidate":
            cand_alts.setdefault(a["cand"], []).append(j)
    for k, js in cand_alts.items():
        B.row(o[js], np.ones(len(js)), -math.inf, 1.0, "one_format")
    new_js = [j for j, a in enumerate(alts) if a["type"] == "candidate"]
    ex_js = [j for j, a in enumerate(alts) if a["type"] == "existing"]
    rows_info["max_open"] = B.row(o[new_js], np.ones(len(new_js)), -math.inf, p["max_open"], "max_open") if new_js else None
    rows_info["max_close"] = B.row(o[ex_js], np.ones(len(ex_js)), len(ex_js) - p["max_close"], math.inf, "max_close") if ex_js else None
    # relocation links: r_jk (close existing j, open candidate k within radius) waives the closure cost
    reloc = []
    for j in ex_js:
        for k, js in cand_alts.items():
            a0, a1 = alts[j], alts[js[0]]
            if haversine(a0["lat"], a0["lon"], a1["lat"], a1["lon"]) <= p["relocation_radius_km"]:
                reloc.append((j, k))
    r = B.var(len(reloc), 0, 1, integer=True, cost=p["closure_cost_k"] if obj_w in ("npv", "cost") else 0.0, name="reloc") if reloc else []
    for n, (j, k) in enumerate(reloc):
        B.row([r[n], o[j]], [1, 1], -math.inf, 1.0, "reloc_close")
        B.row([r[n]] + list(o[cand_alts[k]]), [1] + [-1] * len(cand_alts[k]), -math.inf, 0.0, "reloc_open")
    if reloc:
        rows_info["max_relocate"] = B.row(r, np.ones(len(r)), -math.inf, p["max_relocate"], "max_relocate")
    # budget: capex + closure cost - waived relocation closure cost <= budget  (closure cost on (1-o_j) for existing)
    bidx = list(o[new_js]) + list(o[ex_js]) + list(r)
    bco = [alts[j]["capex_k"] for j in new_js] + [-p["closure_cost_k"]] * len(ex_js) + [-p["closure_cost_k"]] * len(r)
    rows_info["budget"] = B.row(bidx, bco, -math.inf, p["budget_k"] - p["closure_cost_k"] * len(ex_js), "budget")
    # separation between selected candidates
    ck = list(cand_alts)
    for x1 in range(len(ck)):
        for x2 in range(x1 + 1, len(ck)):
            a1, a2 = alts[cand_alts[ck[x1]][0]], alts[cand_alts[ck[x2]][0]]
            if haversine(a1["lat"], a1["lon"], a2["lat"], a2["lon"]) < p["min_separation_km"]:
                B.row(list(o[cand_alts[ck[x1]]]) + list(o[cand_alts[ck[x2]]]), [1] * (len(cand_alts[ck[x1]]) + len(cand_alts[ck[x2]])), -math.inf, 1.0, "separation")
    # coverage: population share within coverage_minutes of an open focal facility >= requirement
    cov_e = E_t <= p["coverage_minutes"]
    base_cov_mask = np.zeros(nI, bool)
    ex_set = set(ex_js)
    for i_, j_ in zip(E_i[cov_e], E_j[cov_e]):
        if j_ in ex_set:
            base_cov_mask[i_] = True
    base_cov = float(Pi[base_cov_mask].sum() / max(Pi.sum(), 1))
    req = p["coverage_min_share"]
    if req is None:
        req = base_cov  # default: do not reduce modeled population coverage below the baseline
    z = B.var(nI, 0, 1, name="z")
    if obj_w == "coverage":
        for i_ in range(nI):
            B.cost[z[i_]] += Pi[i_] / max(Pi.sum(), 1)
    Rz = np.r_[np.arange(nI), np.arange(nI)[0:0]]
    cov_rows_r = list(np.arange(nI)) + list(E_i[cov_e]); cov_rows_c = list(z) + list(o[E_j[cov_e]]); cov_rows_v = [1.0] * nI + [-1.0] * int(cov_e.sum())
    B.rows_bulk(cov_rows_r, cov_rows_c, cov_rows_v, np.full(nI, -np.inf), np.zeros(nI), "z_le_cover")
    rows_info["coverage"] = B.row(z, Pi / max(Pi.sum(), 1), req - 1e-9, math.inf, "coverage_min")
    progress(f"model built: {len(B.lb)} vars, {B.nr} rows; solving with HiGHS")
    # warm start: the unchanged baseline network (retain all, open nothing) is feasible by construction
    x0 = np.zeros(len(B.lb))
    o0 = np.array([1.0 if a["type"] == "existing" else 0.0 for a in alts]); x0[o] = o0
    if p["formulation"] == "choice":
        t0v = 1.0 / (c_i + np.bincount(E_i, weights=E_a * o0[E_j], minlength=nI)); x0[t] = t0v; x0[w] = t0v[E_i] * o0[E_j]
    else:
        pb = E_a / (c_i[E_i] + E_a)
        alloc = Di[E_i] * pb * o0[E_j]
        tot = np.bincount(E_i, weights=alloc, minlength=nI)
        allp = np.bincount(E_i, weights=E_a, minlength=nI); smax = Di * allp / (c_i + allp)
        fac = np.minimum(1.0, smax / np.maximum(tot, 1e-12))
        x0[q] = alloc * fac[E_i]
        capj = np.array([a["capacity_k"] for a in alts]); used = np.bincount(E_j, weights=x0[q], minlength=nJ)
        sc = np.minimum(1.0, capj / np.maximum(used, 1e-12)); x0[q] *= sc[E_j]
        x0[u] = Di - np.bincount(E_i, weights=x0[q], minlength=nI)
    x0[z] = base_cov_mask.astype(float)
    res = B.solve(sense_max=obj_w != "cost", time_limit=p["time_limit_s"], gap=p["mip_gap"], start=x0)
    out = {"params": p, "solver": {k: v for k, v in res.items() if k not in ("x", "row_value")}, "baseline_coverage_share": base_cov,
           "coverage_requirement": req, "n_demand_points_res8": nI, "n_alternatives": nJ, "n_edges": nE, "n_candidates": prob["cand"].height,
           "formulation": p["formulation"]}
    st = res["status"]
    out["result_class"] = ("optimal" if st == "Optimal" else "feasible_time_limited" if (res["x"] is not None and "limit" in st.lower())
                           else "infeasible" if "nfeasible" in st else "failed" if res["x"] is None else "feasible")
    if res["x"] is None:
        out["diagnostics"] = diagnose_infeasibility(p, base_cov, alts, prob) if out["result_class"] == "infeasible" else {"message": st}
        out["total_seconds"] = round(time.time() - t_start, 2)
        return out
    x = res["x"]; rv = res["row_value"]
    open_ = x[o] > 0.5
    decisions = []
    for j, a in enumerate(alts):
        if a["type"] == "existing":
            decisions.append({"action": "retain" if open_[j] else "close", "branch_id": a["branch_id"], "h3": a["h3"], "lat": a["lat"], "lon": a["lon"], "format": "existing"})
        elif open_[j]:
            decisions.append({"action": "open", "h3": a["h3"], "lat": a["lat"], "lon": a["lon"], "format": a["format"], "capex_k": a["capex_k"], "opex_k": a["opex_k"],
                              "label": "H3 res-9 analytical site (not a verified real-estate parcel)"})
    for n, (j, k) in enumerate(reloc):
        if x[r[n]] > 0.5:
            for d in decisions:
                if d.get("branch_id") == alts[j]["branch_id"]:
                    d["action"] = "relocate_from"
            for d in decisions:
                if d["action"] == "open" and d["h3"] == alts[cand_alts[k][0]]["h3"]:
                    d["action"] = "relocate_to"; d["relocated_branch_id"] = alts[j]["branch_id"]
    Qj = np.bincount(E_j, weights=x[flow_vars] * flow_coef, minlength=nJ)
    for d in decisions:
        for j, a in enumerate(alts):
            if a["h3"] == d["h3"] and open_[j] and (a["type"] == "existing") == (d["format"] == "existing"):
                d["milp_modeled_deposits_k"] = float(Qj[j])
    # validation of the exact linearization against direct computation
    if p["formulation"] == "choice":
        direct_t = 1.0 / (c_i + np.bincount(E_i, weights=E_a * open_[E_j], minlength=nI))
        out["linearization_check"] = {"max_abs_t_error": float(np.abs(direct_t - x[t]).max()),
                                      "max_abs_prob_error": float(np.abs((E_a * open_[E_j] * direct_t[E_i]) - E_a * x[w]).max()),
                                      "max_rel_t_error": float(np.abs(direct_t - x[t]).max() / direct_t.max())}
    # binding constraints
    bind = []
    def slack(rid):
        return min(abs(rv[rid] - B.rlb[rid]) if np.isfinite(B.rlb[rid]) else np.inf, abs(B.rub[rid] - rv[rid]) if np.isfinite(B.rub[rid]) else np.inf)
    for nm in ("budget", "max_open", "max_close", "max_relocate", "coverage"):
        rid = rows_info.get(nm)
        if rid is not None:
            s_ = slack(rid)
            if s_ < 1e-4 * max(1.0, abs(rv[rid])):
                bind.append(nm)
    ncap = int(sum(slack(rid) < 1e-3 * max(1.0, abs(rv[rid]) + 1) and open_[k] for k, rid in enumerate(rows_info["capacity"])))
    if ncap:
        bind.append(f"capacity ({ncap} facilities)")
    out["binding_constraints"] = bind
    cov_share = float(sum(Pi[i_] for i_ in range(nI) if any(open_[j_] for j_ in E_j[cov_e][E_i[cov_e] == i_])) / max(Pi.sum(), 1)) if nI < 30000 else None
    capex = sum(alts[j]["capex_k"] for j in new_js if open_[j])
    closures = sum(1 for j in ex_js if not open_[j])
    nrel = int(sum(x[rr] > 0.5 for rr in r)) if len(r) else 0
    out["decisions"] = decisions
    out["summary"] = {"opened": int(sum(open_[j] for j in new_js)) - nrel, "closed": closures - nrel, "relocated": nrel, "retained": int(sum(open_[j] for j in ex_js)),
                      "capex_k": capex, "closure_costs_k": (closures - nrel) * p["closure_cost_k"],
                      "annual_opex_new_k": sum(alts[j]["opex_k"] for j in new_js if open_[j]),
                      "annual_opex_saved_k": closures * p["opex_existing_k"], "milp_objective": res["objective"], "coverage_share_after": cov_share,
                      "annuity_factor": AF, "annuity_factor_new_ramped": AFn}
    out["post_evaluation"] = post_evaluate(huff, base, p, decisions, prob, AF, AFn)
    out["total_seconds"] = round(time.time() - t_start, 2)
    out["assumptions"] = {"margin": p["margin"], "discount_rate": p["discount_rate"], "formats": {k: FORMATS[k] for k in p["formats"]}, "ramp": RAMP,
                          "closure_cost_k": p["closure_cost_k"], "opex_existing_k": p["opex_existing_k"],
                          "note": "Costs, margins, capacities and format effects are explicit assumptions, not observed data."}
    return out


def post_evaluate(huff, base, p, decisions, prob, AF, AFn):
    """Re-simulate the selected configuration on the full res-9 Huff model and recompute incremental NPV."""
    f = base.fac
    close_ids = {d["branch_id"] for d in decisions if d["action"] in ("close", "relocate_from")}
    opens = [d for d in decisions if d["action"] in ("open", "relocate_to")]
    f2 = f.with_columns(pl.when(pl.col("branch_id").is_in(list(close_ids))).then(False).otherwise(pl.col("open")).alias("open"))
    bank_name = f.filter(pl.col("cert") == p["focal_cert"])["bank_name"][0] if (f["cert"] == p["focal_cert"]).any() else "focal"
    if opens:
        add = pl.DataFrame({"fid": list(range(f.height, f.height + len(opens))), "branch_id": [-(i + 1) for i in range(len(opens))], "cert": [p["focal_cert"]] * len(opens),
                            "bank_name": [bank_name] * len(opens), "h3": [d["h3"] for d in opens], "lat": [d["lat"] for d in opens], "lon": [d["lon"] for d in opens],
                            "deposits_k": [0.0] * len(opens), "flag_booking_outlier": [False] * len(opens), "attract": [prob["focal_A_med"]] * len(opens),
                            "fmt_mult": [FORMATS[d["format"]]["attract"] for d in opens], "open": [True] * len(opens), "kind": ["proposed"] * len(opens),
                            "format": [d["format"] for d in opens]})
        f2 = pl.concat([f2, add.select(f2.columns).cast(f2.schema)])
    cmp_ = compare(huff, base, Network(f2), p["focal_cert"], demand_growth=p["demand_growth"], beta=p["beta"], competitor_mult=p["competitor_mult"])
    cmp_.pop("per_facility")
    capex = sum(FORMATS[d["format"]]["capex_k"] for d in opens)
    opex_new = sum(FORMATS[d["format"]]["opex_k"] for d in opens)
    gross = cmp_["gross_new_site_deposits_k"]; redistribution = cmp_["same_bank_redistribution_k"]
    nreloc = sum(1 for d in decisions if d["action"] == "relocate_from")
    nclose = len(close_ids) - nreloc
    npv = (p["margin"] * (AFn * gross + AF * redistribution) - capex - AF * opex_new - nclose * p["closure_cost_k"] + AF * len(close_ids) * p["opex_existing_k"])
    cmp_["incremental_npv_k"] = float(npv)
    cmp_["npv_label"] = "scenario estimate from assumed margin/costs; not actual profitability or investment return"
    return cmp_


def diagnose_infeasibility(p, base_cov, alts, prob):
    msgs = []
    if p["coverage_min_share"] is not None and p["coverage_min_share"] > base_cov + 0.05:
        msgs.append(f"coverage requirement {p['coverage_min_share']:.3f} exceeds baseline coverage {base_cov:.3f}; may need more openings than max_open/budget allow")
    if p["budget_k"] < 0:
        msgs.append("negative budget")
    locked = [a for a in alts if a["type"] == "existing" and a["branch_id"] in p["locked_branch_ids"]]
    if locked:
        msgs.append(f"{len(locked)} locked branches cannot be closed")
    if not msgs:
        msgs.append("HiGHS reported infeasibility; no constraint was relaxed. Try lowering coverage requirement or raising budget/max_open.")
    return {"messages": msgs, "constraints_not_relaxed": True}
