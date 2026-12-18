#!/usr/bin/env bash
# Reproduce every artifact from public sources (CPU, ~25 min on 4 cores, ~1.2 GB disk).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
(cd pipelines && $PY fdic_sod.py && $PY download_census.py && $PY features.py)
(cd modeling && $PY dataset.py)
(cd modeling/gnn && $PY pretrain.py)
(cd modeling/baseline && $PY train.py)
(cd modeling/gnn && $PY train_supervised.py sage && $PY train_supervised.py hetero)
(cd modeling/spatial_interaction && $PY huff.py)
(cd modeling && $PY score.py)
$PY -m pytest -q tests
