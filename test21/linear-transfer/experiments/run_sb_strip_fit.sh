#!/usr/bin/env bash
# Small -> Base+ closed-form maps with the no-object terms stripped: statistics, solve, gain, state-level evaluation.
# GPU 0 only (GPU 1 belongs to the fine-tuning pipeline). Run after `sb_strip_closed_form.py measure`.
# Progress marker: $N/FIT_DONE (or FIT_FAILED). Resumable: accumulate checkpoints every 500 cases.
W=/workspace/linear-transfer-large-20261108
N=runs/sb-linear-20261113
cd "$W" && mkdir -p logs
. /workspace/cmmt-design-review-20261104/env.sh >/dev/null 2>&1
export PYTHONPATH=src:experiments:$PYTHONPATH CUDA_VISIBLE_DEVICES=0
S="python experiments/sb_strip_closed_form.py"
rm -f $N/FIT_DONE $N/FIT_FAILED
set -e
trap 'echo failed > $N/FIT_FAILED' ERR
$S accumulate --run $N --splits development,fit --workers 6 --checkpoint 500 > logs/sb_accumulate.log 2>&1
$S check-plain --run $N > logs/sb_check_plain.log 2>&1
$S solve --run $N > logs/sb_solve.log 2>&1
$S gain --run $N --workers 4 > logs/sb_gain.log 2>&1
$S evaluate --run $N --workers 6 > logs/sb_evaluate.log 2>&1
date > $N/FIT_DONE
