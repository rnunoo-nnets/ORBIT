# syntax=docker/dockerfile:1.7
# Build context: repository root.  docker build -f backend/Dockerfile -t orbit-api .
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv/orbit
COPY backend/requirements.txt backend/requirements.txt
# Optional build secret "ca": extra CA bundle for build environments behind a TLS-inspecting proxy (never baked into the image)
RUN --mount=type=secret,id=ca,required=false sh -c 'if [ -s /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi; pip install --no-cache-dir -r backend/requirements.txt'
COPY pipelines/config.py pipelines/config.py
COPY modeling/__init__.py modeling/common.py modeling/dataset.py modeling/metrics.py modeling/
COPY modeling/baseline/ modeling/baseline/
COPY modeling/spatial_interaction/ modeling/spatial_interaction/
COPY modeling/optimization/ modeling/optimization/
COPY backend/app backend/app
# serving artifacts (produced offline by the pipeline; see README)
COPY data/processed/cells.parquet data/processed/cell_acs.parquet data/processed/cell_lodes_year.parquet data/processed/branches.parquet data/processed/quality_report.json data/processed/
COPY data/raw/census_manifest.json data/raw/fdic_sod.meta.json data/raw/
COPY artifacts/serving artifacts/serving
COPY artifacts/models artifacts/models
COPY artifacts/embeddings/cell_index.parquet artifacts/embeddings/cell_emb_lodes2023.npy artifacts/embeddings/
RUN useradd -m orbit && mkdir -p /srv/orbit/state && chown -R orbit /srv/orbit/state
USER orbit
ENV ORBIT_DB=/srv/orbit/state/orbit_demo.sqlite
WORKDIR /srv/orbit/backend
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:%s/api/health' % __import__('os').environ.get('PORT','8000'))"
# PORT is set by most hosts. Set ORBIT_HOST=:: where IPv6 private networking is needed (e.g. Railway).
CMD ["sh", "-c", "exec uvicorn app.main:app --host ${ORBIT_HOST:-0.0.0.0} --port ${PORT:-8000} --workers 1"]
