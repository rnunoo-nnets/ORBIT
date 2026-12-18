"""Benchmark challengers: naive persistence, GLM, GLM + spatial lags, XGBoost, XGBoost + graph embeddings.
Writes artifacts/models/metrics_baselines.json and persists fitted models for scoring."""
import json, sys, pickle, time
from pathlib import Path
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_sets, splits_existing, splits_new, X, conformal_width, evaluate, ARTIFACTS  # noqa: E402

MODEL_DIR = ARTIFACTS / "models"; MODEL_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20261218


def market_totals():
    from common import PROCESSED
    b = pl.read_parquet(PROCESSED / "branches.parquet").filter(pl.col("in_study_cells") & ~pl.col("flag_zero_deposits") & ~pl.col("flag_booking_outlier"))
    return dict(b.group_by("year").agg(pl.col("deposits_k").sum().log().alias("m")).iter_rows())


def add_market(df, mk):
    o = df["origin"].to_numpy(); h = df["h"].to_numpy()
    chg = np.array([mk[a + b] - mk[a] for a, b in zip(o, h)])
    trail = np.array([(mk[a] - mk[max(a - 5, 2012)]) / max(min(5, a - 2012), 1) for a in o])
    return df.with_columns(pl.Series("mkt_chg", chg), pl.Series("trail_g", trail))


def fill_hist(df):
    if "dep_lag1" not in df.columns:
        return df
    return df.with_columns(pl.col("dep_lag1").fill_null(pl.col("dep_log_t")), pl.col("dep_lag2").fill_null(pl.col("dep_log_t")),
                           pl.col("growth_1").fill_null(0), pl.col("growth_2").fill_null(0))


def fit_glm(S, cols):
    m = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=1.0))
    m.fit(X(fill_hist(S["train"]), cols), S["train"]["y_fit"].to_numpy())
    return m, lambda d: m.predict(X(fill_hist(d), cols)) + d["offset"].to_numpy()


def fit_xgb(S, cols, emb=False):
    params = dict(n_estimators=2000, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
                  reg_lambda=1.0, objective="reg:squarederror", early_stopping_rounds=100, random_state=SEED, n_jobs=4, tree_method="hist")
    m = xgb.XGBRegressor(**params)
    m.fit(X(S["train"], cols, emb=emb), S["train"]["y_fit"].to_numpy(), eval_set=[(X(S["val"], cols, emb=emb), S["val"]["y_fit"].to_numpy())], verbose=False)
    return m, lambda d: m.predict(X(d, cols, emb=emb)) + d["offset"].to_numpy()


def run_task(name, S, groups, has_hist):
    k0, lag, site, hist = groups["k0"], groups["lag"], groups["site"], groups["hist"]
    base = k0 + site + (hist if has_hist else [])
    full = k0 + lag + site + (hist if has_hist else [])
    models = {}
    if has_hist:
        models["naive_persistence"] = (None, lambda d: d["dep_log_t"].to_numpy())
        models["naive_trailing_market_growth"] = (None, lambda d: d["offset"].to_numpy())
    else:
        med = S["train"].group_by("h").agg(pl.col("y").median().alias("m"))
        mm = dict(zip(med["h"].to_list(), med["m"].to_list()))
        models["naive_cohort_median"] = (mm, lambda d: np.array([mm.get(int(h), np.nan) for h in d["h"]]))
    models["glm"] = fit_glm(S, base)
    models["glm_spatial_lag"] = fit_glm(S, full)
    models["xgboost"] = fit_xgb(S, full)
    models["xgboost_graph_emb"] = fit_xgb(S, full, emb=True)
    out, fitted = {}, {}
    for mname, (m, pred) in models.items():
        t0 = time.time()
        w = conformal_width(S["val"]["y"].to_numpy(), pred(S["val"]), S["val"]["h"].to_numpy())
        res = {"val": evaluate(S["val"], pred(S["val"]), w)["overall"], "conformal_halfwidth_log": w}
        for sp in [k for k in S if k.startswith("test")]:
            if S[sp].height:
                res[sp] = evaluate(S[sp], pred(S[sp]), w)
        res["features"] = len(full if "spatial" in mname or "xgb" in mname else base) + (64 if "emb" in mname else 0)
        res["score_seconds"] = round(time.time() - t0, 2)
        out[mname] = res
        fitted[mname] = (m, w)
        print(name, mname, {k: (v["overall"]["wape"] if isinstance(v, dict) and "overall" in v else None) for k, v in res.items() if k.startswith("test")})
    # ablations on XGBoost (feature groups removed)
    abl = {}
    comp = [c for c in full if c.startswith(("br_k", "dep_k", "banks_k"))]
    lodes = [c for c in full if c.startswith(("rac_", "wac_"))]
    variants = {"minus_competition": [c for c in full if c not in comp], "minus_lodes": [c for c in full if c not in lodes],
                "minus_bank_context": [c for c in full if c not in ("own_k5", "bank_mkt_dep_log", "bank_mkt_branches", "bank_assets_log")]}
    if has_hist:
        variants["minus_deposit_history"] = [c for c in full if c not in hist]
    test_key = [k for k in S if k.startswith("test")][0]
    if has_hist:
        test_key = "test_oot_oracle_market"
    for v, cols in variants.items():
        m, pred = fit_xgb(S, cols)
        w = conformal_width(S["val"]["y"].to_numpy(), pred(S["val"]), S["val"]["h"].to_numpy())
        abl[v] = {test_key: evaluate(S[test_key], pred(S[test_key]), w)["overall"]}
    out["_ablation_xgboost"] = abl
    # SHAP (TreeSHAP via XGBoost pred_contribs) on the out-of-time test split
    m = fitted["xgboost"][0]
    contrib = m.get_booster().predict(xgb.DMatrix(X(S[test_key], full)), pred_contribs=True)
    names = full + ["horizon"]
    imp = np.abs(contrib[:, :-1]).mean(0)
    order = np.argsort(-imp)[:20]
    out["_shap_xgboost_top20"] = [{"feature": names[i], "mean_abs_shap_log": round(float(imp[i]), 5)} for i in order]
    # choose production scorer by VALIDATION wape (test never used for selection)
    cand = {k: v for k, v in out.items() if not k.startswith("_") and not k.startswith("naive")}
    best = min(cand, key=lambda k: cand[k]["val"]["wape"])
    out["_selected_by_validation"] = best
    pickle.dump({"model": fitted[best][0], "width": fitted[best][1], "cols": full if best != "glm" else base, "emb": "emb" in best, "name": best, "target": "log_change" if name == "existing" else "log_level"},
                open(MODEL_DIR / f"scorer_{name}.pkl", "wb"))
    pickle.dump({"model": fitted["xgboost"][0], "cols": full, "width": fitted["xgboost"][1]}, open(MODEL_DIR / f"xgb_{name}.pkl", "wb"))
    return out


def main():
    ex, nw, groups = load_sets()
    Se, Sn = splits_existing(ex), splits_new(nw)
    # existing branches: model the log change from origin deposits (persistence offset); new branches: level
    # Market-relative target: branch log change minus realized market log change over the same horizon.
    # End-to-end forecasts need a market-growth assumption: trailing 5-year market CAGR known at origin (point-in-time).
    mk = market_totals()
    Se = {k: add_market(v, mk) for k, v in Se.items()}
    Se = {k: v.with_columns((pl.col("y") - pl.col("dep_log_t") - pl.col("mkt_chg")).alias("y_fit"),
                            (pl.col("dep_log_t") + pl.col("h") * pl.col("trail_g")).alias("offset")) for k, v in Se.items()}
    for k in [k for k in Se if k.startswith("test")]:
        Se[k + "_oracle_market"] = Se[k].with_columns((pl.col("dep_log_t") + pl.col("mkt_chg")).alias("offset"))
    Sn = {k: v.with_columns(pl.col("y").alias("y_fit"), pl.lit(0.0).alias("offset")) for k, v in Sn.items()}
    sizes = {"existing": {k: v.height for k, v in Se.items()}, "new": {k: v.height for k, v in Sn.items()}}
    print(sizes)
    res = {"split_sizes": sizes, "existing_branch": run_task("existing", Se, groups, True), "new_branch": run_task("new", Sn, groups, False)}
    (MODEL_DIR / "metrics_baselines.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
