#!/usr/bin/env bash
# Evaluator smoke: arm_parent (a link to the parent) must equal tf on one M3-VOS case, and match the six-direction run.
set -eo pipefail
cd "$(dirname "$0")"
root=$(pwd -P); run=$HOME/cmmt-six-direction-training
. "$run/env.sh"
export REVIEW_ROOT="$root" PAIR_ROOT="$run/small-to-large"
export PYTHONPATH="$root:$root/source/src:$PYTHONPATH:/workspace/cmmt-design-review-20261104/pylibs"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID TQDM_DISABLE=1 REVIEW_GPU_FRACTION=.9
export CUDA_VISIBLE_DEVICES=GPU-8c8eeb2a-6154-347a-e856-2837a62e6ad9
python3 -u unseen_eval.py --dataset m3vos --tag smoke-eval --names 0001_open_cup_1 --fractions 0.5 --method transformer=tf --method parent=arm_parent
