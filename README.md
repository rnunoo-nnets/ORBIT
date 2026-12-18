# ORBIT by NNETS LLC

**Operational & Real-Time Branch Intelligence Twin.** *Intelligence for every location. Strategy for every network.*

ORBIT is an independent, public-data geospatial decision-support prototype for bank branch networks. This repository contains a
working **Chicago metro vertical slice** (13 Illinois and Indiana counties of CBSA 16980): data pipelines, H3 resolution-9 features,
graph neural networks, benchmark forecasters, a Huff spatial-interaction simulator, HiGHS mixed-integer optimization, a FastAPI backend,
and a Next.js marketing site plus analytics app.

> Research prototype. Not affiliated with any bank. No confidential, employer or nonpublic data. Forecasts and simulations are decision support, not approved investments.

## What is real in this build (verified 2026-12-18)

| Area | Result |
|---|---|
| FDIC SOD | 38,797 branch-years 2012-2026 (June 30), 3,473 distinct branches, 2,135 in 2026; deposits in $ thousands |
| Geography | 122,049 H3 res-9 land cells (Lake Michigan and unpopulated cells dropped), parents res 5-8 |
| Census | ACS 2020-2024 5-year block groups allocated to cells (population 9,371,595 preserved exactly); LODES8 OD/RAC/WAC 2012-2024 |
| Graph | 122k cells; adjacency 651k, commute 183k (+reverse), similarity 976k edges; branch/bank snapshots with competes/sibling edges |
| Embeddings | self-supervised hetero-GNN, 64-d, held-out commute link AUC 0.992 |
| Forecasting | 8 methods benchmarked on out-of-time (origin 2021 → 2022-2026) and spatial holdouts (table below) |
| Simulator | Huff model, demand conserved to ~1e-9, attractiveness calibrated to SOD 2026 |
| Optimization | HiGHS MILP, exact choice linearization validated (max t error ~1e-13), capacitated variant, infeasibility reporting |
| App | 20+ REST endpoints, versioned scenarios (SQLite), bounded job queue, deterministic Copilot |
| Tests | 9 pytest (data, leakage, models, simulator, MILP, API) + 6 Playwright browser tests, passing locally and against the Docker containers |

### Existing-branch forecast results (test, dollar-weighted WAPE; lower is better)

| Model | OOT end-to-end | OOT, realized market growth | Spatial holdout | R² (log) | 80% coverage |
|---|---|---|---|---|---|
| naive persistence | **0.214** | 0.214 | **0.189** | 0.844 | 92% |
| trailing market growth | 0.290 | 0.213 | 0.261 | 0.836 | 86% |
| GLM | 0.292 | 0.235 | 0.255 | 0.849 | 77% |
| GLM + spatial lags | 0.293 | 0.234 | 0.261 | 0.845 | 77% |
| XGBoost | 0.302 | 0.241 | 0.279 | 0.860 | 62% |
| XGBoost + graph embeddings | 0.314 | 0.240 | 0.288 | 0.864 | 62% |
| GraphSAGE | 0.269 | 0.218 | 0.240 | 0.867 | 77% |
| Heterogeneous GNN | 0.261 | **0.204** | 0.234 | **0.873** | 81% |

Read honestly: naive persistence has the lowest end-to-end WAPE; the heterogeneous GNN is the best learned model and beats persistence only
when realized market growth is supplied. The production scorer was chosen on 2021 validation (XGBoost + embeddings) before the test was read,
and has not been swapped after seeing test results. New-branch (de novo) forecasts are weak (WAPE 0.87-1.02 on 2022-2026 cohorts; sparse data).
The Huff out-of-time backtest shows no useful correlation between modeled and observed redistribution (Spearman -0.08), so cannibalization
outputs are hypotheses.

## Not done / blocked

- **Public HTTPS deployment**: not done. No hosting account or credentials were provided. Containers are built and tested locally (see below).
- **OpenStreetMap**: not ingested (download.geofabrik.de dropped connections from the build environment). No OSM features are used.
- **County Business Patterns, BEA/BLS/FRED, NCUA**: not ingested.
- **Routed travel times** (OSRM/Valhalla): not implemented; a labeled distance proxy is used.
- **Multi-tenancy**: single isolated, resettable demo workspace only. No enterprise security is claimed.
- **LLM Copilot**: no LLM API was authorized; Copilot is a deterministic tool router.
- **Contact/demo inquiry workflow**: not configured.

## Run locally

```bash
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/run_pipeline.sh            # downloads public data, builds features, trains, scores, tests (~25 min CPU)
(cd backend && ../.venv/bin/uvicorn app.main:app --port 8000)
(cd frontend && npm ci && npx next build && npx next start -p 3000)   # http://localhost:3000
```

Or with Docker (artifacts must exist first): `docker compose up --build` → web on :3000, API on :8000 (OpenAPI docs at `/docs`).
Behind a TLS-inspecting proxy, pass its CA as a build secret: `ORBIT_BUILD_CA=/path/ca.pem docker compose build`.

Browser tests: `cd frontend && CHROME_PATH=/usr/bin/google-chrome npx playwright test`. Python tests: `.venv/bin/python -m pytest -q tests`.

## Layout

```
pipelines/     config, FDIC SOD download, Census/LODES download, H3 feature build
modeling/      dataset (point-in-time), baseline/ (GLM, XGBoost), gnn/ (graph, pretrain, supervised), spatial_interaction/ (Huff), optimization/ (MILP), score.py
backend/app/   FastAPI (main, store, twin, jobs, scenarios, copilot)
frontend/      Next.js 15 + MapLibre + deck.gl H3HexagonLayer + Recharts; Playwright tests
tests/         pytest
docs/          architecture, methodology/model card, data dictionary, API, costs and scaling
```

See `docs/` and the in-app Methodology page for the mathematics, assumptions and limitations.
