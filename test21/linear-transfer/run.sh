#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${LINEAR_TRANSFER_PYTHON:-}" ]]; then
  PYTHON="$LINEAR_TRANSFER_PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]] && "$ROOT/.venv/bin/python" -c 'import torch, numpy' 2>/dev/null; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="$ROOT/../sam2/.venv/bin/python"
fi
if [[ ! -x "$PYTHON" ]]; then
  echo 'Python runtime missing. Run setup.sh or set LINEAR_TRANSFER_PYTHON.' >&2
  exit 1
fi
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
exec "$PYTHON" -m linear_transfer "$@"
