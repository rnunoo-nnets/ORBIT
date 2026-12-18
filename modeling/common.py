"""Shared split logic, embeddings lookup and evaluation driver for all benchmark models."""
import sys
from pathlib import Path
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import PROCESSED, ARTIFACTS  # noqa: E402
from dataset import HORIZONS, feature_sets  # noqa: E402
from metrics import regression_metrics, morans_i  # noqa: E402

TRAIN_CUTOFF = 2020   # labels <= 2020 fit the model
VAL_YEAR = 2021       # labels in 2021: early stopping + conformal calibration
TEST_ORIGIN = 2021    # out-of-time test: origin 2021, labels 2022-2026
EMB_DIR = ARTIFACTS / "embeddings"
_emb_cache = {}


def embeddings_for(h3s, lodes_years):
    idx = pl.read_parquet(EMB_DIR / "cell_index.parquet").with_row_index("i")
    pos = dict(zip(idx["h3"].to_list(), idx["i"].to_list()))
    out = np.zeros((len(h3s), 64), dtype=np.float32)
    for ly in np.unique(lodes_years):
        if ly not in _emb_cache:
            _emb_cache[ly] = np.load(EMB_DIR / f"cell_emb_lodes{min(int(ly), 2023)}.npy")
        m = lodes_years == ly
        out[m] = _emb_cache[ly][[pos[c] for c in np.asarray(h3s)[m]]]
    return out


def long_format(df, origin_col="origin"):
    """Wide (one row per origin, y_h1..y_h5) -> long rows with horizon feature and label year."""
    parts = []
    for h in HORIZONS:
        parts.append(df.with_columns(pl.lit(h).alias("h"), pl.col(f"y_h{h}").alias("y"),
                                     (pl.col(origin_col) + h).alias("label_year")))
    return pl.concat(parts).filter(pl.col("y").is_not_null())


def splits_existing(df):
    lf = long_format(df)
    train_mask = (~pl.col("spatial_holdout")) & (~pl.col("spatial_buffer"))
    return {
        "train": lf.filter(train_mask & (pl.col("label_year") <= TRAIN_CUTOFF)),
        "val": lf.filter(train_mask & (pl.col("label_year") == VAL_YEAR)),
        "test_oot": lf.filter(train_mask & (pl.col("origin") == TEST_ORIGIN)),
        "test_spatial": lf.filter(pl.col("spatial_holdout") & (pl.col("origin") == TEST_ORIGIN)),
    }


def splits_new(df):
    """New-branch cohorts. Age a label lands in year open_year + a - 1. Train on labels <= 2020, val 2021, test cohorts opened >= 2022."""
    parts = []
    for a in HORIZONS:
        parts.append(df.with_columns(pl.lit(a).alias("h"), pl.col(f"y_h{a}").alias("y"), (pl.col("open_year") + a - 1).alias("label_year")))
    lf = pl.concat(parts).filter(pl.col("y").is_not_null())
    return {"train": lf.filter((pl.col("label_year") <= TRAIN_CUTOFF)),
            "val": lf.filter((pl.col("label_year") == VAL_YEAR) & (pl.col("open_year") <= VAL_YEAR)),
            "test_cohorts_2022plus": lf.filter(pl.col("open_year") >= 2022)}


def conformal_width(val_y, val_p, val_h, alpha=0.2):
    """Per-horizon split-conformal absolute residual quantile on the log scale (80% intervals)."""
    w = {}
    for h in HORIZONS:
        m = val_h == h
        r = np.abs(val_y[m] - val_p[m])
        w[h] = float(np.quantile(r, min(1.0, (1 - alpha) * (1 + 1 / max(len(r), 1))))) if len(r) else float(np.quantile(np.abs(val_y - val_p), 1 - alpha))
    return w


def evaluate(split_df, pred, width):
    y = split_df["y"].to_numpy(); h = split_df["h"].to_numpy()
    wv = np.array([width[int(x)] for x in h])
    res = {"overall": regression_metrics(y, pred, pred - wv, pred + wv), "by_horizon": {}}
    for hh in HORIZONS:
        m = h == hh
        if m.sum():
            res["by_horizon"][hh] = regression_metrics(y[m], pred[m], pred[m] - wv[m], pred[m] + wv[m])
    m1 = h == 1
    if m1.sum() > 20:
        res["morans_i_resid_h1"] = morans_i(y[m1] - pred[m1], split_df["lat"].to_numpy()[m1], split_df["lon"].to_numpy()[m1])
    return res


def X(df, cols, add_h=True, emb=False):
    arr = df.select(cols).to_numpy().astype(np.float32)
    if add_h:
        arr = np.c_[arr, df["h"].to_numpy().astype(np.float32)]
    if emb:
        arr = np.c_[arr, embeddings_for(df["h3"].to_numpy(), df["lodes_year"].to_numpy())]
    return arr


def load_sets():
    ex = pl.read_parquet(PROCESSED / "train_existing.parquet")
    nw = pl.read_parquet(PROCESSED / "train_new.parquet")
    return ex, nw, feature_sets()
