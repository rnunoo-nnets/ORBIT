"""Huff-style probabilistic spatial interaction model over H3 res-9 demand cells.

  a_ij = A_j * exp(-beta * T_ij)                  T_ij: drive-minute PROXY (haversine * circuity / speed), not routed time
  P_ij = a_ij / (c_i + sum_k a_ik x_k)            c_i: outside option (digital / out-of-market) attractiveness
  q_ij = D_i * P_ij * x_j,   u_i = D_i * c_i / (c_i + sum_k a_ik x_k)   =>  sum_j q_ij + u_i = D_i (conservation)

D_i is a modeled deposit-potential index (ACS household income aggregate + LODES workplace earnings), scaled so that modeled
branch capture equals observed SOD branch deposits in the calibration year. It is NOT observed residential balances, and the
model does not observe customer residence, branch choice or causal cannibalization.
"""
import json, sys
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import polars as pl
from sklearn.neighbors import BallTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipelines"))
from config import PROCESSED, ARTIFACTS  # noqa: E402

R_EARTH = 6371.0088
CIRCUITY = 1.3
SPEED_KMH = 40.0
MIN_PER_KM = CIRCUITY / SPEED_KMH * 60.0
K_NEAREST = 60
RADIUS_KM = 15.0
CALIB_YEAR = 2026
EARN = {"wac_earn_low": 15000.0, "wac_earn_mid": 30000.0, "wac_earn_high": 80000.0}  # assumed annual earnings per LODES band
FORMATS = {  # assumption-based format catalog (not observed): attractiveness multiplier, capex $k, annual opex $k, capacity $k deposits
    "traditional": {"attract": 1.0, "capex_k": 3500.0, "opex_k": 1100.0, "capacity_k": 400000.0},
    "small_format": {"attract": 0.7, "capex_k": 1500.0, "opex_k": 550.0, "capacity_k": 150000.0},
    "community": {"attract": 0.8, "capex_k": 2000.0, "opex_k": 700.0, "capacity_k": 200000.0},
    "business_banking": {"attract": 0.9, "capex_k": 2800.0, "opex_k": 900.0, "capacity_k": 350000.0},
    "advisory": {"attract": 0.75, "capex_k": 2200.0, "opex_k": 800.0, "capacity_k": 250000.0},
    "digital_assisted": {"attract": 0.55, "capex_k": 900.0, "opex_k": 350.0, "capacity_k": 100000.0},
}


def solve_c0(inside, D, phi):
    """Bisection (log scale) for the outside constant giving a demand-weighted outside share of phi."""
    lo, hi = 1e-6, 1e6
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        share = (D * mid / (mid + inside)).sum() / D.sum()
        lo, hi = (mid, hi) if share < phi else (lo, mid)
    return float(np.sqrt(lo * hi))


def to_rad(lat, lon):
    return np.radians(np.c_[lat, lon])


@dataclass
class Network:
    """Facility table: one row per open/closed facility. Existing branches carry FDIC branch_id; proposals get negative ids."""
    fac: pl.DataFrame  # columns: fid, branch_id, cert, bank_name, h3, lat, lon, attract, open(bool), kind ('existing'|'proposed'|'competitor_entry'), format
    notes: list = field(default_factory=list)


class HuffModel:
    def __init__(self, params=None):
        self.cells = pl.read_parquet(PROCESSED / "cells.parquet").select("h3", "lat", "lon", "county_fips", "h3_r8")
        acs = pl.read_parquet(PROCESSED / "cell_acs.parquet")
        lodes = pl.read_parquet(PROCESSED / "cell_lodes_year.parquet").filter(pl.col("lodes_year") == 2023)
        c = self.cells.join(acs.select("h3", "population", "households", "agg_income_est"), on="h3", how="left").join(
            lodes.select("h3", *EARN.keys(), "wac_jobs"), on="h3", how="left").fill_null(0)
        self.cells = c
        self.lat, self.lon = c["lat"].to_numpy(), c["lon"].to_numpy()
        self.tree = BallTree(to_rad(self.lat, self.lon), metric="haversine")
        self.params = {"beta": 0.10, "outside_share": 0.25, "work_weight": 0.25, **(params or {})}
        self.base_index = c["agg_income_est"].to_numpy() + self.params["work_weight"] * sum(c[k].to_numpy() * v for k, v in EARN.items())
        self.scale = 1.0
        self.c0 = 1.0

    # ---------- facilities ----------
    def baseline_network(self, year=CALIB_YEAR):
        b = pl.read_parquet(PROCESSED / "branches.parquet").filter((pl.col("year") == year) & pl.col("in_study_cells"))
        nb = b.group_by("cert").len("bank_branches")
        b = b.join(nb, on="cert")
        fac = b.select(pl.int_range(0, pl.len()).alias("fid"), "branch_id", "cert", "bank_name", "h3", "lat", "lon", "deposits_k",
                       "flag_booking_outlier", pl.lit(1.0).alias("attract"), pl.lit(1.0).alias("fmt_mult"), pl.lit(True).alias("open"),
                       pl.lit("existing").alias("kind"), pl.lit("existing").alias("format"))
        return Network(fac)

    def _pairs(self, lat, lon):
        """Sparse cell-facility pairs: each cell's K nearest facilities within RADIUS_KM."""
        ftree = BallTree(to_rad(lat, lon), metric="haversine")
        k = min(K_NEAREST, len(lat))
        dist, idx = ftree.query(to_rad(self.lat, self.lon), k=k)
        dist_km = dist * R_EARTH
        ii = np.repeat(np.arange(len(self.lat)), k)
        jj, dd = idx.reshape(-1), dist_km.reshape(-1)
        m = dd <= RADIUS_KM
        return ii[m], jj[m], dd[m] * MIN_PER_KM

    def _extra_pairs(self, lat, lon, offset):
        """Pairs for added facilities: all cells within RADIUS_KM of each proposal."""
        if len(lat) == 0:
            return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
        ind, dist = self.tree.query_radius(to_rad(lat, lon), r=RADIUS_KM / R_EARTH, return_distance=True)
        ii = np.concatenate(ind); jj = np.concatenate([np.full(len(a), offset + n) for n, a in enumerate(ind)])
        return ii, jj, np.concatenate(dist) * R_EARTH * MIN_PER_KM

    def pairs_for(self, net: "Network"):
        f = net.fac
        nb = int((f["kind"] == "existing").sum())
        key = (nb, float(f["lat"][:nb].sum()))
        if getattr(self, "_pair_key", None) != key:
            self._base_pairs = self._pairs(f["lat"][:nb].to_numpy(), f["lon"][:nb].to_numpy())
            self._pair_key = key
        ei, ej, et = self._extra_pairs(f["lat"][nb:].to_numpy(), f["lon"][nb:].to_numpy(), nb)
        bi, bj, bt = self._base_pairs
        return np.r_[bi, ei], np.r_[bj, ej], np.r_[bt, et]

    def simulate(self, net: Network, demand_growth=1.0, beta=None, competitor_mult=1.0, focal_cert=None):
        beta = self.params["beta"] if beta is None else beta
        f = net.fac
        ii, jj, tt = self.pairs_for(net)
        A = f["attract"].to_numpy() * f["fmt_mult"].to_numpy()
        if focal_cert is not None and competitor_mult != 1.0:
            A = np.where(f["cert"].to_numpy() == focal_cert, A, A * competitor_mult)
        x = f["open"].to_numpy().astype(float)
        a = A[jj] * np.exp(-beta * tt) * x[jj]
        D = self.base_index * self.scale * demand_growth
        denom = self.c0 + np.bincount(ii, weights=a, minlength=len(D))
        q = D[ii] * a / denom[ii]
        qj = np.bincount(jj, weights=q, minlength=len(f))
        u = D * self.c0 / denom
        cons = float(np.abs(np.bincount(ii, weights=q, minlength=len(D)) + u - D).max())
        return {"q_fac": qj, "u_cell": u, "D": D, "pairs": (ii, jj, tt, q), "conservation_max_abs_err": cons, "denom": denom}

    # ---------- calibration ----------
    def calibrate(self, year=CALIB_YEAR, iters=60):
        """Fixed (assumed) distance decay; branch attractiveness A_j fitted by iterative balancing so modeled capture reproduces
        observed SOD deposits (booking-office outliers capped at the 99th percentile). D is scaled so that total modeled branch
        capture = observed total and the demand-weighted outside share = assumption. A_j is therefore FITTED, not validated;
        see backtest() for an out-of-time check of modeled redistribution."""
        net = self.baseline_network(year)
        obs = net.fac["deposits_k"].to_numpy().astype(float)
        cap = np.quantile(obs[obs > 0], 0.99)
        target = np.clip(obs, 1.0, cap)
        phi = self.params["outside_share"]
        D0 = self.base_index
        self.scale = target.sum() / (1 - phi) / D0.sum()
        A = np.ones(len(obs))
        ii, jj, tt = self.pairs_for(net)
        e = np.exp(-self.params["beta"] * tt)
        D = D0 * self.scale
        self.c0 = 1.0
        for it in range(iters):
            a = A[jj] * e
            inside = np.bincount(ii, weights=a, minlength=len(D))
            # outside constant chosen so the demand-weighted outside share equals phi
            self.c0 = solve_c0(inside, D, phi)
            denom = self.c0 + inside
            qj = np.bincount(jj, weights=D[ii] * a / denom[ii], minlength=len(A))
            A *= (target / np.maximum(qj, 1e-9)) ** 0.7
            A /= np.median(A)
        net = Network(net.fac.with_columns(pl.Series("attract", A)))
        s = self.simulate(net)
        pred = s["q_fac"]
        self.A_base = A
        rep = {"calibration_year": year, "beta_per_min_assumed": self.params["beta"], "outside_share_assumed": phi, "c0": self.c0,
               "scale": float(self.scale), "fit_wape_vs_capped_obs": float(np.abs(pred - target).sum() / target.sum()),
               "fit_log_corr": float(np.corrcoef(np.log1p(pred), np.log1p(target))[0, 1]), "iterations": iters,
               "n_facilities": len(A), "modeled_outside_share": float(s["u_cell"].sum() / s["D"].sum()),
               "total_modeled_potential_k": float(s["D"].sum()), "conservation_max_abs_err": s["conservation_max_abs_err"],
               "attractiveness_quantiles": {q: float(np.quantile(A, q)) for q in (0.1, 0.5, 0.9)}}
        self._calib_net = net
        return rep

    def backtest(self, y0=2021, y1=2026):
        """Out-of-time check: calibrate A on the y0 network, change only the network (closures/openings) to y1, and compare the
        modeled change at surviving branches with the observed market-relative change. Correlation is reported, not tuned."""
        net0 = self.baseline_network(y0)
        self.calibrate(y0)
        A0 = dict(zip(net0.fac["branch_id"].to_list(), self.A_base))
        net1 = self.baseline_network(y1)
        ids1 = net1.fac["branch_id"].to_list()
        medA = float(np.median(self.A_base))
        A1 = np.array([A0.get(b, medA) for b in ids1])
        f0 = net0.fac.with_columns(pl.Series("attract", self.A_base))
        f1 = net1.fac.with_columns(pl.Series("attract", A1))
        self._pair_key = None
        s0 = self.simulate(Network(f0))
        self._pair_key = None
        s1 = self.simulate(Network(f1))
        self._pair_key = None
        m0 = dict(zip(net0.fac["branch_id"].to_list(), s0["q_fac"]))
        o0 = dict(zip(net0.fac["branch_id"].to_list(), net0.fac["deposits_k"].to_list()))
        out1 = net1.fac["flag_booking_outlier"].to_list()
        rows = [(b, np.log(q1 / m0[b]), np.log(max(d1, 1) / max(o0[b], 1))) for b, q1, d1, ol in zip(ids1, s1["q_fac"], net1.fac["deposits_k"].to_list(), out1)
                if b in m0 and not ol and o0[b] > 0]
        mod = np.array([r[1] for r in rows]); obs = np.array([r[2] for r in rows])
        obs_rel = obs - np.median(obs)
        from scipy.stats import spearmanr
        affected = np.abs(mod) > 0.02
        return {"y0": y0, "y1": y1, "surviving_branches": len(rows), "closed": len(set(m0) - set(ids1)), "opened": len(set(ids1) - set(m0)),
                "spearman_modeled_vs_observed_change_all": float(spearmanr(mod, obs_rel).statistic),
                "branches_with_modeled_change_gt2pct": int(affected.sum()),
                "spearman_on_affected": float(spearmanr(mod[affected], obs_rel[affected]).statistic) if affected.sum() > 10 else None,
                "note": "Observed changes are market-relative (minus median branch change). Many non-network factors drive deposits."}

    def save(self, path=ARTIFACTS / "models" / "huff_params.json", report=None):
        net = self._calib_net
        pl.DataFrame({"branch_id": net.fac["branch_id"], "attract": self.A_base}).write_parquet(path.with_name("huff_attractiveness.parquet"))
        path.write_text(json.dumps({"params": self.params, "c0": self.c0, "scale": self.scale, "report": report,
                                    "travel_proxy": {"circuity": CIRCUITY, "speed_kmh": SPEED_KMH, "min_per_km": MIN_PER_KM},
                                    "sparsity": {"k_nearest": K_NEAREST, "radius_km": RADIUS_KM}, "formats": FORMATS, "earn_assumptions": EARN}, indent=2))

    @classmethod
    def load(cls, path=ARTIFACTS / "models" / "huff_params.json"):
        js = json.loads(path.read_text())
        m = cls(js["params"]); m.c0, m.scale = js["c0"], js["scale"]
        m.A_table = pl.read_parquet(path.with_name("huff_attractiveness.parquet"))
        return m

    def calibrated_network(self, year=CALIB_YEAR):
        net = self.baseline_network(year)
        f = net.fac.drop("attract").join(self.A_table, on="branch_id", how="left").with_columns(pl.col("attract").fill_null(1.0))
        return Network(f.sort("fid"))


def compare(model: HuffModel, base: Network, prop: Network, focal_cert: int, **kw):
    """Scenario deltas for a focal institution: gross proposed-site capture, same-bank redistribution, capture from competitors and outside."""
    s0, s1 = model.simulate(base, focal_cert=focal_cert, **kw), model.simulate(prop, focal_cert=focal_cert, **kw)
    f0, f1 = base.fac, prop.fac
    foc0 = (f0["cert"].to_numpy() == focal_cert)
    foc1 = (f1["cert"].to_numpy() == focal_cert)
    n0 = len(f0)
    q0 = s0["q_fac"]; q1 = s1["q_fac"]
    # facilities 0..n0-1 are shared (same order); extras are proposals
    existing_focal_before = q0[foc0].sum()
    existing_focal_after = q1[:n0][foc0].sum()
    new_mask = np.zeros(len(f1), bool); new_mask[n0:] = True
    gross_new = q1[new_mask & foc1].sum()
    comp_before = q0[~foc0].sum(); comp_after = q1[:n0][~foc0].sum() + q1[new_mask & ~foc1].sum()
    out_before, out_after = s0["u_cell"].sum(), s1["u_cell"].sum()
    net_incr = (existing_focal_after + gross_new) - existing_focal_before
    return {
        "focal_cert": int(focal_cert),
        "baseline_focal_deposits_k": float(existing_focal_before),
        "proposed_focal_deposits_k": float(existing_focal_after + gross_new),
        "gross_new_site_deposits_k": float(gross_new),
        "same_bank_redistribution_k": float(existing_focal_after - existing_focal_before),
        "captured_from_competitors_k": float(comp_before - comp_after),
        "captured_from_outside_option_k": float(out_before - out_after),
        "net_incremental_network_deposits_k": float(net_incr),
        "demand_conservation_max_abs_err": max(s0["conservation_max_abs_err"], s1["conservation_max_abs_err"]),
        "per_facility": {"before": q0, "after": q1},
        "label": "modeled (Huff spatial interaction, calibrated to FDIC SOD 2026 totals); hypothetical, not observed behavior",
    }


if __name__ == "__main__":
    m = HuffModel()
    bt = m.backtest()
    print("backtest", bt)
    rep = m.calibrate()
    rep["backtest_2021_to_2026"] = bt
    print(rep)
    m.save(report=rep)
