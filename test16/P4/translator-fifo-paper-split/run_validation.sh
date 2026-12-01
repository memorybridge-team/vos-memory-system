#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=/workspace/cutie-p3-20261129
exec 7>job.lock
flock 7
[[ "$(cat phase.txt)" == completed ]]
[[ -z "${1:-}" || "$1" == continuation ]]
eval_args=()
log_prefix=dev
if [[ "${1:-}" == continuation ]]; then
    [[ -s continuation/validation.json && -s continuation/best.pt ]]
    eval_args=(--checkpoint-dir continuation --method paper_split)
    log_prefix=continuation/dev
fi
exec 8>"$root/p6-fifo-v1/run.lock"
flock 8
source /workspace/memory-resume-20261120/env.sh
export PYTHONPATH="$root/p6-final-fifo:$root/p6-fifo-v1:$root/translator-fifo-v1:$root/expanded/full2017-external20/code:$root/upstream:$root/code:/workspace/cmmt-large-prep-20261103/source/src/vos_memory_inspector/_vendor:${PYTHONPATH:-}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
CUDA_VISIBLE_DEVICES=GPU-0c560aa0-beab-2263-ebfa-6afec4e80208 python3 -Bu validate_cut.py --worker 0 "${eval_args[@]}" >>"$log_prefix-0.log" 2>&1 &
worker0=$!
CUDA_VISIBLE_DEVICES=GPU-8c8eeb2a-6154-347a-e856-2837a62e6ad9 python3 -Bu validate_cut.py --worker 1 "${eval_args[@]}" >>"$log_prefix-1.log" 2>&1 &
worker1=$!
status=0
wait "$worker0" || status=1
wait "$worker1" || status=1
[[ "$status" == 0 ]]
printf '%s\n' VALIDATION_ROLLOUTS_COMPLETE
