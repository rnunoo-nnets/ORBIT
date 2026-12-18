"""GNN architectures: relation-specific heterogeneous encoder with learned gated fusion, and a homogeneous GraphSAGE baseline.

Layer update for node i of type t:
  h_i' = LN( h_i + Dropout(GELU( W_self h_i + sum_r alpha_ir * M_r(i) )) )
  alpha_ir = softmax_r( q^T tanh(W_g M_r(i)) )        (learned gate over relations, per node)
  M_r(i)   = mean_{j in N_r(i)} W_r h_j               (weighted mean for commute flows)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import scatter


class WeightedMeanConv(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.lin = nn.Linear(dim_in, dim_out, bias=False)

    def forward(self, x_src, edge_index, n_dst, w=None):
        s, d = edge_index
        msg = self.lin(x_src)[s]
        if w is None:
            return scatter(msg, d, dim=0, dim_size=n_dst, reduce="mean")
        num = scatter(msg * w[:, None], d, dim=0, dim_size=n_dst, reduce="sum")
        den = scatter(w, d, dim=0, dim_size=n_dst, reduce="sum").clamp_min(1e-6)
        return num / den[:, None]


class GatedHeteroLayer(nn.Module):
    def __init__(self, relations, node_types, dim, dropout=0.2):
        super().__init__()
        self.relations = relations  # list of (src_type, rel, dst_type)
        self.convs = nn.ModuleDict({rel: WeightedMeanConv(dim, dim) for _, rel, _ in relations})
        self.self_lin = nn.ModuleDict({t: nn.Linear(dim, dim) for t in node_types})
        self.gate = nn.ModuleDict({t: nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1, bias=False)) for t in node_types})
        self.norm = nn.ModuleDict({t: nn.LayerNorm(dim) for t in node_types})
        self.drop = nn.Dropout(dropout)
        self.last_gates = {}

    def forward(self, h, edges, weights):
        out = {}
        for t in h:
            msgs, names = [], []
            for s, rel, d in self.relations:
                if d != t or rel not in edges:
                    continue
                msgs.append(self.convs[rel](h[s], edges[rel], h[t].shape[0], weights.get(rel)))
                names.append(rel)
            agg = self.self_lin[t](h[t])
            if msgs:
                M = torch.stack(msgs, dim=1)  # [N, R, D]
                a = torch.softmax(self.gate[t](M).squeeze(-1), dim=1)  # [N, R]
                self.last_gates[t] = (names, a.detach().mean(0).cpu())
                agg = agg + (a.unsqueeze(-1) * M).sum(1)
            out[t] = self.norm[t](h[t] + self.drop(F.gelu(agg)))
        return out


class HeteroEncoder(nn.Module):
    def __init__(self, in_dims: dict, relations, hidden=128, out=64, layers=3, dropout=0.2):
        super().__init__()
        self.inp = nn.ModuleDict({t: nn.Sequential(nn.Linear(d, hidden), nn.GELU()) for t, d in in_dims.items()})
        self.layers = nn.ModuleList([GatedHeteroLayer(relations, list(in_dims), hidden, dropout) for _ in range(layers)])
        self.out = nn.ModuleDict({t: nn.Linear(hidden, out) for t in in_dims})

    def forward(self, x: dict, edges: dict, weights: dict):
        h = {t: self.inp[t](v) for t, v in x.items()}
        for layer in self.layers:
            h = layer(h, edges, weights)
        return {t: self.out[t](v) for t, v in h.items()}

    def gate_summary(self):
        res = {}
        for i, l in enumerate(self.layers):
            for t, (names, a) in l.last_gates.items():
                res[f"layer{i}_{t}"] = dict(zip(names, [round(float(v), 4) for v in a]))
        return res


class SAGEEncoder(nn.Module):
    """Homogeneous GraphSAGE (sampled-compatible) baseline: 3 layers, 128 hidden, 64-d output."""

    def __init__(self, in_dim, hidden=128, out=64, layers=3, dropout=0.2):
        super().__init__()
        dims = [in_dim] + [hidden] * (layers - 1) + [out]
        self.convs = nn.ModuleList([SAGEConv(dims[i], dims[i + 1]) for i in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(dims[i + 1]) for i in range(layers - 1)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = self.drop(F.gelu(self.norms[i](x)))
        return x


class MultiHorizonHead(nn.Module):
    def __init__(self, dim_in, horizons=5, hidden=128, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim_in, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, horizons))

    def forward(self, z):
        return self.net(z)


def masked_mse(pred, y):
    m = ~torch.isnan(y)
    if m.sum() == 0:
        return pred.sum() * 0
    return ((pred[m] - y[m]) ** 2).mean()
