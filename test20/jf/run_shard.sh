#!/usr/bin/env bash
# usage: bash run_shard.sh <gpu> <shard> <shards> <direction>   (both cohorts, all names, this shard)
set -uo pipefail
J=$(cd "$(dirname "$0")" && pwd); T=$(dirname "$J")
gpu=$1; shard=$2; shards=$3; d=$4
. "$J/env.sh"
export CUDA_VISIBLE_DEVICES=$gpu PAIR_ROOT="$T/runs/train/$d" GEMINI_RUN="$T/runs/train/$d" REVIEW_GPU_FRACTION=${REVIEW_GPU_FRACTION:-0.30}
rc=0
for cohort in paper-puma full-m3; do
  ds=m3vos; fr=0.5; [[ $cohort == paper-puma ]] && { ds=pumavos; fr=0.25,0.5,0.75; }
  names="$(cat "$J/$cohort.gpu0.names"),$(cat "$J/$cohort.gpu1.names")"
  python3 -u "$J/gemini_eval.py" --dataset $ds --tag "$cohort/$d" --names "$names" --shard $shard --shards $shards \
     --fractions $fr --method gemini=gemini 2>&1 | tr "\r" "\n" >> "$J/logs/$cohort.$d.s$shard.log"
  r=${PIPESTATUS[0]}; [[ $r != 0 ]] && rc=$r
  echo "$(date -Is) $cohort $d shard$shard/$shards gpu$gpu rc=$r" >> "$J/logs/done.log"
done
exit $rc
