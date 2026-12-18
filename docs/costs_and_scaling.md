# Resource needs, estimated running costs and scaling plan (estimates, not quotes)

**Measured here (4 vCPU, 16 GB, CPU only)**: full pipeline ≈ 25 min; GNN pretraining ≈ 5 min; HeteroGNN ≈ 5 min; API memory ≈ 2-3 GB (122k cells, 7M sparse Huff pairs);
choice MILP for one county ≈ 1-5 s, multi-county up to the 45-90 s time limit.

**Hosting estimate for this slice (labelled estimate; verify current provider pricing before purchase)**: API container needs ~4 GB RAM / 2 vCPU
(free tiers are insufficient); web container ~512 MB. Order of magnitude: tens of US dollars per month on a container host; artifacts ~120 MB.
No paid resource has been purchased.

**Nationwide plan**: partition by state/CBSA with boundary halos; ~1.0 billion res-9 cells is infeasible to render or allocate densely, so keep
res-9 only for populated cells (~10-20M), aggregate to res 7/8 for display (vector tiles), run training per region with neighborhood sampling,
move state to Postgres/PostGIS + object storage, and run solver jobs on autoscaled workers with per-tenant quotas. Add routed travel times (OSRM)
per region, NCUA credit unions as a separately validated source, and point-in-time OSM via historical extracts.
