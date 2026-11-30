#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
root=/workspace/cutie-p3-20261129
exec 7>run.lock
flock -n 7 || exit 1
source /workspace/memory-resume-20261120/env.sh
export CUDA_VISIBLE_DEVICES=GPU-0c560aa0-beab-2263-ebfa-6afec4e80208
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$root/translator-fifo-v1:$root/expanded/full2017-external20/code:$root/upstream:$root/code:/workspace/cmmt-large-prep-20261103/source/src/vos_memory_inspector/_vendor:${PYTHONPATH:-}"
if [[ "${1:-}" == "--time-davis" ]]; then
    python3 -u time_davis.py
else
    python3 -u evaluate_fifo.py "$@"
fi
