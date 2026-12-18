# Architecture

```
public sources ──> pipelines/ ──> data/processed (Parquet) ──> modeling/ (offline training, batch scoring) ──> artifacts/{models,embeddings,serving}
                                                                                                                │
browser ──> Next.js (marketing, /app, /methodology) ──/api rewrite──> FastAPI (read-only store + Huff + HiGHS jobs + scenarios SQLite)
```

- **Offline**: all training and scoring happen in batch (`scripts/run_pipeline.sh`). No model trains on a web request.
- **Serving image** contains no torch: XGBoost scorers, the Huff model, HiGHS and precomputed GNN outputs (embeddings, metrics).
- **Map API**: `/api/h3/layers?layer&res&bbox` aggregates res-9 cells to res 5-8 by sum, mean or weighted mean; res 9 is only served for small viewports (≤60k cells).
- **Jobs**: one-worker queue, max 4 queued, solver time limit ≤ 90 s, ≤ 60 screened candidates, ≤ 4 counties per run. POST rate limit 30/min per client.
- **State**: SQLite (`ORBIT_DB`) holds versioned scenarios and an audit log (no secrets) for the single `demo` workspace. Multi-tenant enterprise design
  (organization-scoped configs, assets, scenarios, model versions, roles, Postgres/PostGIS) is a planned extension and is **not** implemented.
- **Copilot**: deterministic intent router over fixed read-only tools; no arbitrary SQL, no writes, untrusted text is never executed.
