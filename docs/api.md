# API

Interactive OpenAPI docs: `http://localhost:8000/docs`. All responses label data status (observed / derived / modeled / forecast / simulated).

GET  /api/health · /api/markets · /api/banks · /api/branches (year, cert, county, service_type, min/max_deposits_k, bbox, limit, offset)
GET  /api/branches/{id} (history, forecast, simulated MOB, modeled catchment, neighbors) · /api/branches/{id}/forecast
GET  /api/h3/layers (catalog) · /api/h3/layers?layer=&res=5..9&bbox= · /api/h3/{res9_cell}
GET  /api/candidates (sort, county, cert for bank-specific rescoring, bbox, exclude, limit, offset) · POST /api/candidates/evaluate
GET  /api/market/{market_id}/summary?cert= · /api/models · /api/models/metrics · /api/data/sources
POST /api/scenarios · GET /api/scenarios · GET|PUT|DELETE /api/scenarios/{id} · POST /api/scenarios/{id}/duplicate · POST /api/scenarios/{id}/simulate · POST /api/scenarios/reset
POST /api/optimization/run · GET /api/optimization/jobs/{id} · GET /api/optimization/jobs/{id}/results
POST /api/assistant/query
