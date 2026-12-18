"""Supervised GNN forecasters: GraphSAGE (homogeneous cell graph) and heterogeneous gated GNN (cells, branches, banks).

Each origin year T gets its own snapshot built only from information available at T:
  cell inputs  = LODES(T-3) k0 features + SOD(T) competition k0 + pretrained 64-d H3 embedding for LODES(T-3)
  branch nodes = branches reported in SOD(T); features = site/bank context + deposit history up to T
  bank nodes   = institutions present in SOD(T)
Regional subgraph: cells within k<=2 (H3) of any branch or new-branch site (boundary halo), edges restricted to it.
Heads: existing-branch head (market-relative log change, horizons 1-5) and a separate new-branch head (log level, ages 1-5)
that sees only pre-opening inputs (snapshot Y-1, no deposit history).
"""
import json, sys, time, pickle
from pathlib import Path
import numpy as np
import polars as pl
import torch
import h3

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "baseline"))
from graph import CellIndex, cell_graph  # noqa: E402
from models import HeteroEncoder, SAGEEncoder, MultiHorizonHead, masked_mse  # noqa: E402
from common import load_sets, splits_existing, splits_new, conformal_width, evaluate, EMB_DIR, ARTIFACTS, TRAIN_CUTOFF, VAL_YEAR  # noqa: E402
from train import market_totals, add_market, fill_hist  # noqa: E402
from dataset import HORIZONS  # noqa: E402

SEED = 20261218
MODEL_DIR = ARTIFACTS / "models"
REL = [("cell", "adj", "cell"), ("cell", "commute", "cell"), ("cell", "rev_commute", "cell"), ("cell", "similar", "cell"),
       ("cell", "hosts", "branch"), ("branch", "in", "cell"), ("bank", "owns", "branch"), ("branch", "of", "bank"),
       ("branch", "competes", "branch"), ("branch", "sibling", "branch")]


def std(a, mu, sd):
    return (a - mu) / sd


class SnapshotBuilder:
    def __init__(self):
        self.ci = CellIndex()
        self.full = {}
        self.rings = pl.read_parquet(Path(ARTIFACTS).parent / "data" / "processed" / "branch_ring_year.parquet")

    def cell_feats(self, T):
        ly = T - 3
        if ly not in self.full:
            g = cell_graph(self.ci, lodes_year=ly, od_year=2012)
            emb = np.load(EMB_DIR / f"cell_emb_lodes{ly}.npy")
            self.full[ly] = (g, emb)
        g, emb = self.full[ly]
        r = pl.DataFrame({"h3": self.ci.ids}).join(self.rings.filter(pl.col("year") == T).select("h3", "br_k0", "dep_k0", "banks_k0"), on="h3", how="left").fill_null(0)
        comp = np.c_[r["br_k0"].to_numpy(), np.log1p(r["dep_k0"].to_numpy()), r["banks_k0"].to_numpy()].astype(np.float32)
        x = np.c_[g["x"].numpy(), comp, emb]
        return g, x

    def build(self, T, ex_rows, new_rows, branch_cols, new_cols):
        g, xall = self.cell_feats(T)
        sites = set(ex_rows["h3"].to_list()) | set(new_rows["h3"].to_list())
        keep = set()
        for c in sites:
            keep |= set(h3.grid_disk(c, 2))
        gidx = np.array(sorted(self.ci.pos[c] for c in keep if c in self.ci.pos))
        local = -np.ones(len(self.ci), dtype=np.int64); local[gidx] = np.arange(len(gidx))
        edges, weights = {}, {}
        for rel in ("adj", "commute", "similar"):
            e = g[rel].numpy(); m = (local[e[0]] >= 0) & (local[e[1]] >= 0)
            edges[rel] = torch.tensor(local[e[:, m]])
            if rel == "commute":
                weights["commute"] = g["commute_w"][torch.tensor(m)]
        edges["rev_commute"] = edges["commute"].flip(0); weights["rev_commute"] = weights["commute"]
        # branches
        b_cell = torch.tensor([local[self.ci.pos[c]] for c in ex_rows["h3"]])
        nb = ex_rows.height
        edges["hosts"] = torch.stack([b_cell, torch.arange(nb)]); edges["in"] = edges["hosts"].flip(0)
        certs = ex_rows["cert"].to_list(); bank_ids = {c: i for i, c in enumerate(sorted(set(certs)))}
        bk = torch.tensor([bank_ids[c] for c in certs])
        edges["owns"] = torch.stack([bk, torch.arange(nb)]); edges["of"] = edges["owns"].flip(0)
        # competition / sibling edges via H3 disks
        cell_to_b = {}
        for i, c in enumerate(ex_rows["h3"]):
            cell_to_b.setdefault(c, []).append(i)
        cs, cd, ss, sd_ = [], [], [], []
        for i, c in enumerate(ex_rows["h3"]):
            for k in range(0, 6):
                for n in (h3.grid_ring(c, k) if k else [c]):
                    for j in cell_to_b.get(n, []):
                        if j == i:
                            continue
                        if certs[j] == certs[i]:
                            ss.append(j); sd_.append(i)
                        elif k <= 3:
                            cs.append(j); cd.append(i)
        edges["competes"] = torch.tensor([cs, cd], dtype=torch.long).reshape(2, -1)
        edges["sibling"] = torch.tensor([ss, sd_], dtype=torch.long).reshape(2, -1)
        bank_df = ex_rows.group_by("cert").agg(pl.col("bank_mkt_dep_log").first(), pl.col("bank_mkt_branches").first(), pl.col("bank_assets_log").first())
        bank_df = pl.DataFrame({"cert": sorted(bank_ids)}).join(bank_df, on="cert", how="left").fill_null(0)
        snap = {"x": {"cell": torch.tensor(xall[gidx], dtype=torch.float32),
                      "branch": torch.tensor(fill_hist(ex_rows).select(branch_cols).fill_null(0).to_numpy(), dtype=torch.float32),
                      "bank": torch.tensor(bank_df.select("bank_mkt_dep_log", "bank_mkt_branches", "bank_assets_log").to_numpy(), dtype=torch.float32)},
                "edges": edges, "weights": weights, "branch_cell": b_cell,
                "new_cell": torch.tensor([local[self.ci.pos[c]] for c in new_rows["h3"]], dtype=torch.long),
                "new_x": torch.tensor(new_rows.select(new_cols).fill_null(0).to_numpy(), dtype=torch.float32),
                "homo_edges": torch.cat([edges["adj"], edges["commute"], edges["rev_commute"], edges["similar"]], 1),
                "n_cells": len(gidx)}
        return snap


class Forecaster(torch.nn.Module):
    def __init__(self, kind, dims, hidden=128, emb=64):
        super().__init__()
        self.kind = kind
        if kind == "hetero":
            self.enc = HeteroEncoder({"cell": dims["cell"], "branch": dims["branch"], "bank": dims["bank"]}, REL, hidden=hidden, out=emb, layers=3, dropout=0.2)
            self.head_ex = MultiHorizonHead(emb + dims["branch"])
        else:
            self.enc = SAGEEncoder(dims["cell"], hidden=hidden, out=emb, layers=3, dropout=0.2)
            self.head_ex = MultiHorizonHead(emb + dims["branch"])
        self.head_new = MultiHorizonHead(emb + dims["new"])
        self.register_buffer("new_mean", torch.full((5,), 11.0))  # set from training labels; new head predicts a residual

    def forward(self, s):
        if self.kind == "hetero":
            z = self.enc(s["x"], s["edges"], s["weights"])
            zc, zb = z["cell"], z["branch"]
        else:
            zc = self.enc(s["x"]["cell"], s["homo_edges"])
            zb = zc[s["branch_cell"]]
        ex = self.head_ex(torch.cat([zb, s["x"]["branch"]], 1))  # signed market-relative log change
        nw = (self.head_new(torch.cat([zc[s["new_cell"]], s["new_x"]], 1)) + self.new_mean).clamp(0, 17) if len(s["new_cell"]) else None
        return ex, nw


def label_matrix(rows, ycols, mask_fn):
    Y = np.full((rows.height, 5), np.nan, dtype=np.float32)
    for h in HORIZONS:
        v = rows[ycols[h]].to_numpy().astype(np.float32)
        ok = mask_fn(rows, h)
        Y[:, h - 1] = np.where(ok & ~np.isnan(v), v, np.nan)
    return torch.tensor(Y)


def main(kind="hetero", epochs=50):
    torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(4)
    ex, nw, groups = load_sets()
    mk = market_totals()
    branch_cols = groups["site"] + groups["hist"]
    new_cols = groups["site"]
    # market-relative change targets for existing branches
    ex = ex.with_columns([pl.lit(None, dtype=pl.Float64).alias(f"rel_h{h}") for h in HORIZONS])
    o = ex["origin"].to_numpy()
    for h in HORIZONS:
        chg = np.array([mk.get(a + h, np.nan) - mk[a] for a in o])
        ex = ex.with_columns((pl.col(f"y_h{h}") - pl.col("dep_log_t") - pl.Series(chg)).alias(f"rel_h{h}"))
    trainable = ~(ex["spatial_holdout"] | ex["spatial_buffer"]).to_numpy()
    sb = SnapshotBuilder()
    origins_fit = list(range(2015, 2021))
    snaps = {}
    t0 = time.time()
    for T in range(2015, 2026):
        er = ex.filter(pl.col("origin") == T)
        nr = nw.filter(pl.col("origin") == T)
        if er.height == 0:
            er = ex.filter(pl.col("origin") == 2021).head(0)
        s = sb.build(T, er if er.height else ex.filter(pl.col("origin") == min(T, 2026)), nr, branch_cols, new_cols)
        tr = trainable[(ex["origin"] == T).to_numpy()] if er.height else np.zeros(0, bool)
        s["ex_rows"], s["new_rows"] = er, nr
        s["Y_tr"] = label_matrix(er, {h: f"rel_h{h}" for h in HORIZONS}, lambda r, h: ((r["origin"] + h) <= TRAIN_CUTOFF).to_numpy() & tr)
        s["Y_va"] = label_matrix(er, {h: f"rel_h{h}" for h in HORIZONS}, lambda r, h: ((r["origin"] + h) == VAL_YEAR).to_numpy() & tr)
        s["N_tr"] = label_matrix(nr, {h: f"y_h{h}" for h in HORIZONS}, lambda r, h: ((r["open_year"] + h - 1) <= TRAIN_CUTOFF).to_numpy())
        s["N_va"] = label_matrix(nr, {h: f"y_h{h}" for h in HORIZONS}, lambda r, h: ((r["open_year"] + h - 1) == VAL_YEAR).to_numpy())
        snaps[T] = s
        print("snapshot", T, s["n_cells"], "cells", er.height, "branches", nr.height, "new", {k: int(v.shape[1]) for k, v in s["edges"].items()}, f"{time.time()-t0:.0f}s", flush=True)
    # standardize with training-origin statistics
    def stats(key, sub):
        a = torch.cat([snaps[T]["x"][key] if sub is None else snaps[T][sub] for T in origins_fit])
        return a.mean(0), a.std(0) + 1e-6
    norm = {k: stats(k, None) for k in ("cell", "branch", "bank")}
    norm["new"] = stats(None, "new_x") if False else (torch.cat([snaps[T]["new_x"] for T in origins_fit if len(snaps[T]["new_x"])]).mean(0),
                                                       torch.cat([snaps[T]["new_x"] for T in origins_fit if len(snaps[T]["new_x"])]).std(0) + 1e-6)
    for s in snaps.values():
        for k in ("cell", "branch", "bank"):
            s["x"][k] = std(s["x"][k], *norm[k])
        s["new_x"] = std(s["new_x"], *norm["new"])
    dims = {"cell": snaps[2015]["x"]["cell"].shape[1], "branch": len(branch_cols), "bank": 3, "new": len(new_cols)}
    model = Forecaster(kind, dims)
    allN = torch.cat([snaps[T]["N_tr"] for T in origins_fit])
    model.new_mean.copy_(torch.nanmean(allN, 0).nan_to_num(11.0))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, patience, hist = 1e9, None, 0, []
    for ep in range(epochs):
        model.train(); tl = 0
        for T in np.random.permutation(origins_fit):
            s = snaps[T]; opt.zero_grad()
            pe, pn = model(s)
            loss = masked_mse(pe, s["Y_tr"]) + (0.5 * masked_mse(pn, s["N_tr"]) if pn is not None else 0)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tl += float(loss)
        model.eval(); vl = 0
        with torch.no_grad():
            for T in origins_fit:
                pe, pn = model(snaps[T])
                vl += float(masked_mse(pe, snaps[T]["Y_va"])) + (0.5 * float(masked_mse(pn, snaps[T]["N_va"])) if pn is not None else 0)
        hist.append({"epoch": ep, "train": tl / len(origins_fit), "val": vl / len(origins_fit)})
        if vl < best - 1e-4:
            best, best_state, patience = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
        if ep % 5 == 0:
            print(kind, hist[-1], f"{time.time()-t0:.0f}s", flush=True)
        if patience >= 12:
            break
    model.load_state_dict(best_state); model.eval()
    # predictions for every snapshot
    pe_rows, pn_rows = [], []
    with torch.no_grad():
        for T, s in snaps.items():
            pe, pn = model(s)
            if s["ex_rows"].height:
                for h in HORIZONS:
                    pe_rows.append(pl.DataFrame({"branch_id": s["ex_rows"]["branch_id"], "origin": s["ex_rows"]["origin"], "h": [h] * s["ex_rows"].height,
                                                 "p_rel": pe[:, h - 1].numpy().astype(np.float64)}))
            if pn is not None:
                for h in HORIZONS:
                    pn_rows.append(pl.DataFrame({"branch_id": s["new_rows"]["branch_id"], "h": [h] * s["new_rows"].height, "p": pn[:, h - 1].numpy().astype(np.float64)}))
    PE = pl.concat(pe_rows).with_columns(pl.col("h").cast(pl.Int32)); PN = pl.concat(pn_rows).with_columns(pl.col("h").cast(pl.Int32))
    # evaluation on the identical splits used by baselines
    Se = {k: add_market(v, mk).with_columns(pl.col("h").cast(pl.Int32)) for k, v in splits_existing(ex).items()}
    Se = {k: v.join(PE, on=["branch_id", "origin", "h"], how="left") for k, v in Se.items()}
    res = {"existing_branch": {}, "new_branch": {}}
    pred = lambda d, oracle=False: d["p_rel"].to_numpy() + d["dep_log_t"].to_numpy() + (d["mkt_chg"].to_numpy() if oracle else d["h"].to_numpy() * d["trail_g"].to_numpy())
    w = conformal_width(Se["val"]["y"].to_numpy(), pred(Se["val"]), Se["val"]["h"].to_numpy())
    res["existing_branch"]["val"] = evaluate(Se["val"], pred(Se["val"]), w)["overall"]
    for k in ("test_oot", "test_spatial"):
        res["existing_branch"][k] = evaluate(Se[k], pred(Se[k]), w)
        res["existing_branch"][k + "_oracle_market"] = evaluate(Se[k], pred(Se[k], True), w)
    res["existing_branch"]["conformal_halfwidth_log"] = w
    Sn = {k: v.with_columns(pl.col("h").cast(pl.Int32)).join(PN, on=["branch_id", "h"], how="left") for k, v in splits_new(nw).items()}
    wn = conformal_width(Sn["val"]["y"].to_numpy(), Sn["val"]["p"].to_numpy(), Sn["val"]["h"].to_numpy())
    res["new_branch"]["val"] = evaluate(Sn["val"], Sn["val"]["p"].to_numpy(), wn)["overall"]
    res["new_branch"]["test_cohorts_2022plus"] = evaluate(Sn["test_cohorts_2022plus"], Sn["test_cohorts_2022plus"]["p"].to_numpy(), wn)
    res["new_branch"]["conformal_halfwidth_log"] = wn
    res["training"] = {"epochs_run": len(hist), "best_val": best, "history_tail": hist[-5:], "seconds": round(time.time() - t0, 1),
                       "params": sum(p.numel() for p in model.parameters()), "fit_origins": origins_fit}
    if kind == "hetero":
        with torch.no_grad():
            model(snaps[2021])
        res["relation_gates_mean_2021"] = model.enc.gate_summary()
        res["graph_snapshot_2021"] = {"cells": snaps[2021]["n_cells"], "branches": snaps[2021]["ex_rows"].height, "banks": int(snaps[2021]["x"]["bank"].shape[0]),
                                      "edges": {k: int(v.shape[1]) for k, v in snaps[2021]["edges"].items()}}
    torch.save({"state": model.state_dict(), "dims": dims, "kind": kind, "norm": norm, "branch_cols": branch_cols, "new_cols": new_cols,
                "width_existing": w, "width_new": wn}, MODEL_DIR / f"gnn_{kind}.pt")
    (MODEL_DIR / f"metrics_gnn_{kind}.json").write_text(json.dumps(res, indent=2, default=float))
    print(kind, "test_oot wape", res["existing_branch"]["test_oot"]["overall"]["wape"], "oracle", res["existing_branch"]["test_oot_oracle_market"]["overall"]["wape"],
          "new", res["new_branch"]["test_cohorts_2022plus"]["overall"]["wape"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "hetero")
