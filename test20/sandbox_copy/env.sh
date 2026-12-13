# Source from the SANDBOX folder: . ./env.sh
SANDBOX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export PATH="$SANDBOX_ROOT/.venv/bin:$PATH"
export PYTHONPATH="$SANDBOX_ROOT:$SANDBOX_ROOT/third_party/sam2${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
