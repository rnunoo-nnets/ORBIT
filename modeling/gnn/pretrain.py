"""Self-supervised H3 embedding pretraining (Region2Vec / HUGAT-inspired, original implementation).

Objectives (weighted multitask): directed commute link prediction (separate origin/destination projections),
H3 adjacency reconstruction, LODES feature reconstruction. Negative sampling by random destination corruption.
Training snapshot: LODES 2012 node features + LODES OD 2012 edges (available long before the first 2015 origin).
10% of commute edges are withheld from message passing and used only for a held-out link-prediction AUC.
Embeddings are then produced inductively for every LODES year (2012-2023) and for the current OD-2023 structure.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graph import CellIndex, cell_graph, graph_stats, GRAPH_DIR  # noqa: E402
from models import HeteroEncoder  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipelines"))
from config import SEED, ARTIFACTS, PROCESSED  # noqa: E402

REL = [("cell", "adj", "cell"), ("cell", "commute", "cell"), ("cell", "rev_commute", "cell"), ("cell", "similar", "cell")]
EMB_DIR = ARTIFACTS / "embeddings"; EMB_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = ARTIFACTS / "models"; MODEL_DIR.mkdir(parents=True, exist_ok=True)


class Pretrainer(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.enc = HeteroEncoder({"cell": in_dim}, REL, hidden=128, out=64, layers=2, dropout=0.1)
        self.src = nn.Linear(64, 64); self.dst = nn.Linear(64, 64)
        self.rec = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, in_dim))

    def embed(self, g):
        edges = {k: g[k] for k in ("adj", "commute", "rev_commute", "similar")}
        return self.enc({"cell": g["x"]}, edges, {"commute": g["commute_w"], "rev_commute": g["commute_w"]})["cell"]


def link_loss(zs, zd, pos, n, gen):
    neg_d = torch.randint(0, n, (pos.shape[1],), generator=gen)
    ps = (zs[pos[0]] * zd[pos[1]]).sum(-1); ns = (zs[pos[0]] * zd[neg_d]).sum(-1)
    return nn.functional.binary_cross_entropy_with_logits(torch.cat([ps, ns]), torch.cat([torch.ones_like(ps), torch.zeros_like(ns)])), ps, ns


def main(epochs=60):
    torch.manual_seed(SEED); np.random.seed(SEED)
    torch.set_num_threads(4)
    ci = CellIndex()
    g = cell_graph(ci, lodes_year=2012, od_year=2012)
    stats = graph_stats(g)
    mu, sd = g["x"].mean(0), g["x"].std(0) + 1e-6
    g["x"] = (g["x"] - mu) / sd
    gen = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(g["commute"].shape[1], generator=gen)
    n_test = int(0.1 * len(perm))
    test_idx, train_idx = perm[:n_test], perm[n_test:]
    com_all, w_all = g["commute"], g["commute_w"]
    g["commute"], g["commute_w"] = com_all[:, train_idx], w_all[train_idx]
    g["rev_commute"] = g["commute"].flip(0)
    test_pos = com_all[:, test_idx]
    model = Pretrainer(g["x"].shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    n = g["x"].shape[0]
    hist = []
    t0 = time.time()
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        z = model.embed(g)
        sub = torch.randint(0, g["commute"].shape[1], (min(200000, g["commute"].shape[1]),), generator=gen)
        l_com, _, _ = link_loss(model.src(z), model.dst(z), g["commute"][:, sub], n, gen)
        sub_a = torch.randint(0, g["adj"].shape[1], (200000,), generator=gen)
        l_adj, _, _ = link_loss(z, z, g["adj"][:, sub_a], n, gen)
        l_rec = nn.functional.mse_loss(model.rec(z), g["x"])
        loss = 1.0 * l_com + 0.5 * l_adj + 0.5 * l_rec
        loss.backward(); opt.step()
        hist.append({"epoch": ep, "loss": float(loss), "commute": float(l_com), "adj": float(l_adj), "recon": float(l_rec)})
        if ep % 10 == 0:
            print(hist[-1], f"{time.time() - t0:.0f}s", flush=True)
    model.eval()
    with torch.no_grad():
        z = model.embed(g)
        _, ps, ns = link_loss(model.src(z), model.dst(z), test_pos, n, gen)
        auc = roc_auc_score(np.r_[np.ones(len(ps)), np.zeros(len(ns))], torch.cat([ps, ns]).numpy())
    print("held-out commute link AUC", auc)
    torch.save({"state": model.state_dict(), "mu": mu, "sd": sd, "in_dim": g["x"].shape[1]}, MODEL_DIR / "pretrain_encoder.pt")
    # inductive embeddings: historical structure (OD 2012) for LODES years 2012-2022, current structure (OD 2023) for 2023
    out = {}
    for ly in range(2012, 2024):
        od = 2012 if ly < 2023 else 2023
        gg = cell_graph(ci, lodes_year=ly, od_year=od)
        gg["x"] = (gg["x"] - mu) / sd
        with torch.no_grad():
            e = model.embed(gg).numpy().astype(np.float32)
        np.save(EMB_DIR / f"cell_emb_lodes{ly}.npy", e)
        if ly == 2023:
            out["current_graph"] = graph_stats(gg)
        print("embedded", ly, od)
    pl.DataFrame({"h3": ci.ids}).write_parquet(EMB_DIR / "cell_index.parquet")
    report = {"pretrain_snapshot": {"lodes_year": 2012, "od_year": 2012}, "graph": stats, "epochs": epochs,
              "heldout_commute_link_auc": float(auc), "history": hist[-5:], "gates": model.enc.gate_summary(),
              "embedding_dim": 64, "seed": SEED, "train_seconds": round(time.time() - t0, 1), **out}
    (MODEL_DIR / "pretrain_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
