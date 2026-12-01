#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
root=/workspace/cutie-p3-20261129
exec 7>job.lock
flock 7
exec 8>"$root/p6-fifo-v1/run.lock"
flock 8
source /workspace/memory-resume-20261120/env.sh
export PYTHONPATH="$root/expanded/full2017-external20/code:$root/upstream:$root/code:/workspace/cmmt-large-prep-20261103/source/src/vos_memory_inspector/_vendor:${PYTHONPATH:-}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
dest=full_validation/mose_state_diagnosis
mkdir -p "$dest"
for program in diagnose_mose diagnose_mose_suffix diagnose_mose_reset; do
    status=0
    CUDA_VISIBLE_DEVICES=GPU-0c560aa0-beab-2263-ebfa-6afec4e80208 python3 -Bu "$program.py" --worker 0 >"$dest/$program-0.log" 2>&1 &
    pid0=$!
    CUDA_VISIBLE_DEVICES=GPU-8c8eeb2a-6154-347a-e856-2837a62e6ad9 python3 -Bu "$program.py" --worker 1 >"$dest/$program-1.log" 2>&1 &
    pid1=$!
    wait "$pid0" || status=1
    wait "$pid1" || status=1
    [[ "$status" == 0 ]] || exit 1
done
python3 -Bu report_mose_diagnosis.py
