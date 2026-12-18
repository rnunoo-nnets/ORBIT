"""Sparse heterogeneous graph construction over H3 res-9 cells, branches and banks.

Relations (cell-cell): adj (H3 1-ring), commute (directed LODES OD home->work, pruned top-10/origin, flow>=2),
rev_commute, similar (8-NN in standardized LODES feature space).
Relations with branches: cell-hosts->branch, branch-in->cell, bank-owns->branch, branch-competes->branch (other banks within k<=3),
branch-sibling->branch (same bank within k<=5).
No dense adjacency is ever built; all edges are COO index tensors.
"""
import sys
from pathlib import Path
import numpy as np
import polars as pl
import torch
import h3
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipelines"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RAW, PROCESSED, STATES, ARTIFACTS  # noqa: E402
from dataset import LODES_VARS, haversine_km, CBD  # noqa: E402

GRAPH_DIR = ARTIFACTS / "graph"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)


class CellIndex:
    def __init__(self):
        cells = pl.read_parquet(PROCESSED / "cells.parquet").sort("h3")
        self.cells = cells
        self.ids = cells["h3"].to_list()
        self.pos = {c: i for i, c in enumerate(self.ids)}
        self.lat = cells["lat"].to_numpy(); self.lon = cells["lon"].to_numpy()

    def __len__(self):
        return len(self.ids)


def adjacency_edges(ci: CellIndex):
    src, dst = [], []
    for i, c in enumerate(ci.ids):
        for n in h3.grid_ring(c, 1):
            j = ci.pos.get(n)
            if j is not None:
                src.append(i); dst.append(j)
    return torch.tensor([src, dst], dtype=torch.long)


def commute_edges(ci: CellIndex, year: int, topk=10, min_flow=2):
    path = GRAPH_DIR / f"commute_{year}.parquet"
    if not path.exists():
        blk = pl.read_parquet(PROCESSED / "blocks.parquet").select("block", "h3")
        frames = []
        for st in STATES.values():
            for part in ("main", "aux"):
                f = RAW / "lodes" / f"{st}_od_{part}_JT00_{year}.csv.gz"
                frames.append(pl.read_csv(f, columns=["w_geocode", "h_geocode", "S000"], schema_overrides={"w_geocode": pl.Utf8, "h_geocode": pl.Utf8}))
        od = pl.concat(frames)
        od = od.join(blk.rename({"block": "h_geocode", "h3": "h_cell"}), on="h_geocode").join(blk.rename({"block": "w_geocode", "h3": "w_cell"}), on="w_geocode")
        od = od.filter(pl.col("h_cell") != pl.col("w_cell")).group_by(["h_cell", "w_cell"]).agg(pl.col("S000").sum().alias("flow"))
        od = od.filter(pl.col("flow") >= min_flow).sort("flow", descending=True).group_by("h_cell").head(topk)
        od.write_parquet(path)
    od = pl.read_parquet(path)
    od = od.filter(pl.col("h_cell").is_in(ci.ids) & pl.col("w_cell").is_in(ci.ids))
    s = torch.tensor([ci.pos[c] for c in od["h_cell"]], dtype=torch.long)
    d = torch.tensor([ci.pos[c] for c in od["w_cell"]], dtype=torch.long)
    w = torch.tensor(np.log1p(od["flow"].to_numpy()), dtype=torch.float)
    return torch.stack([s, d]), w / w.max()


def lodes_k0(ci: CellIndex, lodes_year: int):
    l = pl.read_parquet(PROCESSED / "cell_lodes_year.parquet").filter(pl.col("lodes_year") == lodes_year)
    df = pl.DataFrame({"h3": ci.ids}).join(l, on="h3", how="left").fill_null(0)
    x = np.log1p(df.select(LODES_VARS).to_numpy().astype(np.float32))
    dist = haversine_km(ci.lat, ci.lon, *CBD).astype(np.float32)[:, None] / 50.0
    return np.concatenate([x, dist], axis=1)


def similarity_edges(x: np.ndarray, k=8):
    xs = (x - x.mean(0)) / (x.std(0) + 1e-6)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(xs)
    _, idx = nn.kneighbors(xs)
    src = np.repeat(np.arange(len(x)), k)
    dst = idx[:, 1:].reshape(-1)
    return torch.tensor(np.stack([src, dst]), dtype=torch.long)


def cell_graph(ci: CellIndex, lodes_year: int, od_year: int):
    """Cell-only relational graph for one snapshot. Returns dict of tensors."""
    x = lodes_k0(ci, lodes_year)
    adj = adjacency_edges(ci) if not (GRAPH_DIR / "adj.pt").exists() else torch.load(GRAPH_DIR / "adj.pt")
    torch.save(adj, GRAPH_DIR / "adj.pt")
    com, w = commute_edges(ci, od_year)
    sim = similarity_edges(x)
    return {"x": torch.tensor(x), "adj": adj, "commute": com, "commute_w": w, "rev_commute": com.flip(0), "similar": sim}


def graph_stats(g):
    return {"cells": int(g["x"].shape[0]), "edges": {k: int(v.shape[1]) for k, v in g.items() if k in ("adj", "commute", "rev_commute", "similar")}}
