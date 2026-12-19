# Model card: NEXUS forecasters (Chicago slice, v0.1, 2026-12-18)

**Intended use**: research and decision support for branch network planning; requires independent model review before commercial use.
**Not for**: automated investment approval, credit decisions, or any use involving individuals.

| Item | Detail |
|---|---|
| Target | FDIC SOD branch deposits (June 30), log1p, horizons 1-5 years |
| Existing-branch task | market-relative log change from origin deposits; end-to-end adds trailing 5-y market CAGR known at origin |
| New-branch task | log level at ages 1-5 for de novo branches (established date within one year of first SOD observation), pre-opening inputs only |
| Features | LODES (year T-3) k-ring sums k=0..5; SOD competition at T (or Y-1); bank context; deposit history (existing only); 64-d graph embeddings |
| Splits | train labels ≤2020; validation 2021 (early stopping, selection, conformal); test origin 2021 → 2022-2026; spatial holdout 20% of H3 res-6 areas + buffer |
| Intervals | per-horizon split-conformal 80% from 2021 validation residuals |
| Production scorers | existing: `xgboost_graph_emb`; new: `xgboost_graph_emb` (selected on validation) |
| Known weaknesses | persistence beats learned models end-to-end; new-branch forecasts weak and intervals under-cover; 2020-21 deposit surge in train/val period; booking offices excluded by a percentile rule |
| Explainability | TreeSHAP (XGBoost pred_contribs) for candidate forecasts; relation gate weights reported but not interpreted causally |
| Fairness | aggregate geography only, no protected attributes; access monitored via coverage constraints |

Full metrics: `artifacts/models/metrics_*.json`, `/api/models/metrics`, NEXUS Monitor.
