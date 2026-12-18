# Deploying ORBIT on Railway (orbit.nnets.co)

Two services from this repository. The API has no public domain; the website reaches it over Railway's
private network, and the browser only talks to the website (`/api/*` is proxied by Next.js).

| Service | Root directory | Config file | Variables |
|---|---|---|---|
| `api` | `/` | `/backend/railway.json` | `ORBIT_HOST=::`, `PORT=8000`, `ORBIT_CORS=https://orbit.nnets.co` |
| `web` | `/frontend` | `/frontend/railway.json` | `ORBIT_API_ORIGIN=http://api.railway.internal:8000`, `PORT=3000` |

`ORBIT_API_ORIGIN` is read at build time for the `/api` rewrite (Railway passes service variables to
Docker `ARG`s), so redeploy `web` after changing it.

## Serving bundle (required by the API image)
`backend/Dockerfile` copies the serving artifacts (~88 MB, derived from public FDIC/Census data) from
`data/processed/` and `artifacts/`. They are produced by `scripts/run_pipeline.sh` and are NOT in git.
Before the API can build on a hosted builder they must be supplied, e.g. via a private release asset
downloaded at build time. This is still an open decision.

## Custom domain
`web` -> Settings -> Networking -> Custom domain `orbit.nnets.co` (port 3000). In GoDaddy DNS add:
- `CNAME`, Name `orbit`, Value = the target Railway shows (`xxxx.up.railway.app`), TTL 1 hour.
- `TXT` verification record exactly as Railway shows, if any.

## Notes
- Saved scenarios live in SQLite in the container and reset on redeploy; attach a volume at
  `/srv/orbit/state` to keep them.
- Measured API memory ~540 MB idle in Docker; size the service at >= 1 GB.
