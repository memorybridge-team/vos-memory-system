#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=/workspace/cutie-p3-20261129
exec 7>job.lock
flock -n 7
exec 8>"$root/p6-fifo-v1/run.lock"
flock 8
source /workspace/memory-resume-20261120/env.sh
export PYTHONPATH="$root/expanded/full2017-external20/code:$root/upstream:$root/code:/workspace/cmmt-large-prep-20261103/source/src/vos_memory_inspector/_vendor:${PYTHONPATH:-}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
gpu0=GPU-0c560aa0-beab-2263-ebfa-6afec4e80208
gpu1=GPU-8c8eeb2a-6154-347a-e856-2837a62e6ad9
run_pair() {
    local label="$1" first second status=0
    shift
    CUDA_VISIBLE_DEVICES="$gpu0" python3 -Bu validate_all.py --worker 0 "$@" >>"full_validation/$label-0.log" 2>&1 &
    first=$!
    CUDA_VISIBLE_DEVICES="$gpu1" python3 -Bu validate_all.py --worker 1 "$@" >>"full_validation/$label-1.log" 2>&1 &
    second=$!
    wait "$first" || status=1
    wait "$second" || status=1
    [[ "$status" == 0 ]]
}
if [[ ! -s full_validation/plan.json ]]; then python3 -Bu validate_all.py --prepare; fi
run_pair smoke --smoke
printf '%s\n' SMOKE_COMPLETE
run_pair all
printf '%s\n' FULL_VALIDATION_COMPLETE
python3 -Bu report_full_validation.py
printf '%s\n' REPORT_COMPLETE
