#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
uv --cache-dir "$ROOT/.uv-cache" venv --python "${LINEAR_TRANSFER_PYTHON:-python3.10}" --allow-existing .venv
uv --cache-dir "$ROOT/.uv-cache" pip install --python .venv/bin/python -r requirements.txt
uv --cache-dir "$ROOT/.uv-cache" pip install --python .venv/bin/python --no-build-isolation --no-deps -e .
.venv/bin/python -m unittest discover -s tests -v
