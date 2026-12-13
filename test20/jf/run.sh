#!/usr/bin/env bash
# usage: bash run.sh <gpu> <direction e.g. tiny-to-small>   (both cohorts, this GPU half of the names)
set -uo pipefail
J=$(cd "$(dirname "$0")" && pwd); T=$(dirname "$J")
gpu=$1; d=$2
. "$J/env.sh"
export CUDA_VISIBLE_DEVICES=$gpu PAIR_ROOT="$T/runs/train/$d" GEMINI_RUN="$T/runs/train/$d" REVIEW_GPU_FRACTION=${REVIEW_GPU_FRACTION:-0.90}
mkdir -p "$J/logs"
rc=0
for cohort in paper-puma full-m3; do
  ds=m3vos; fr=0.5; [[ $cohort == paper-puma ]] && { ds=pumavos; fr=0.25,0.5,0.75; }
  python3 -u "$J/gemini_eval.py" --dataset $ds --tag "$cohort/$d" --names "$(cat "$J/$cohort.gpu$gpu.names")" \
     --fractions $fr --method gemini=gemini 2>&1 | tr "\r" "\n" >> "$J/logs/$cohort.$d.gpu$gpu.log"
  r=${PIPESTATUS[0]}; [[ $r != 0 ]] && rc=$r
  echo "$(date -Is) $cohort $d gpu$gpu rc=$r" >> "$J/logs/done.log"
done
exit $rc
