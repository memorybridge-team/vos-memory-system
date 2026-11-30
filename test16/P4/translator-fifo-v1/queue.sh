#!/usr/bin/env bash
set -eo pipefail
root=/workspace/cutie-p3-20261129
prior="$root/expanded/memory-benefit"
job="$root/translator-fifo-v1"
cd "$job"
exec 7>trainer.lock
flock -n 7 || exit 0
phase() { echo "$1" > phase.tmp && mv phase.tmp phase.txt; }
trap 'phase "failed on line $LINENO"' ERR
phase waiting_for_p3
exec 8>"$prior/queue.lock"
flock 8
[[ "$(cat "$prior/phase.txt")" == completed && -s "$prior/RESULTS.md" && -s "$prior/paired.csv" ]]
source /workspace/memory-resume-20261120/env.sh
export CUDA_VISIBLE_DEVICES=GPU-0c560aa0-beab-2263-ebfa-6afec4e80208
[[ "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" == "$CUDA_VISIBLE_DEVICES" ]]
export PYTHONPATH="$root/expanded/full2017-external20/code:$root/upstream:$root/code:/workspace/cmmt-large-prep-20261103/source/src/vos_memory_inspector/_vendor:${PYTHONPATH:-}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
phase training
python3 -u train.py
phase evaluating
python3 -u evaluate.py
phase completed
