"""Evaluation metrics on the dollar scale (thousands USD) and spatial residual autocorrelation."""
import numpy as np
from sklearn.neighbors import NearestNeighbors


def regression_metrics(y_log, p_log, lo_log=None, hi_log=None):
    y, p = np.expm1(y_log), np.expm1(np.clip(p_log, 0, None))
    err = p - y
    denom = np.abs(y).sum()
    ss_res = ((y_log - p_log) ** 2).sum()
    ss_tot = ((y_log - y_log.mean()) ** 2).sum()
    m = {"n": int(len(y)), "mae_k": float(np.abs(err).mean()), "rmse_k": float(np.sqrt((err ** 2).mean())),
         "wape": float(np.abs(err).sum() / denom) if denom > 0 else None, "bias_pct": float(err.sum() / denom) if denom > 0 else None,
         "r2_log": float(1 - ss_res / ss_tot) if ss_tot > 0 else None, "mae_log": float(np.abs(y_log - p_log).mean())}
    if lo_log is not None:
        m["coverage_80"] = float(((y_log >= lo_log) & (y_log <= hi_log)).mean())
    return m


def morans_i(values, lat, lon, k=8):
    if len(values) <= k + 1:
        return None
    X = np.radians(np.c_[lat, lon])
    nn = NearestNeighbors(n_neighbors=k + 1, metric="haversine").fit(X)
    _, idx = nn.kneighbors(X)
    z = values - values.mean()
    num = sum((z[i] * z[idx[i, 1:]]).sum() for i in range(len(z)))
    W = len(z) * k
    return float((len(z) / W) * num / (z ** 2).sum())
