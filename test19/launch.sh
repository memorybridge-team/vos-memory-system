#!/usr/bin/env bash
# Full test19 run: protocol -> three arms trained in parallel on GPU 0 -> J&F on both GPUs -> summary.
# Start detached: setsid nohup ./launch.sh > logs/launch.log 2>&1 < /dev/null &
set -eo pipefail
cd "$(dirname "$0")"
exec 9>launch.lock
flock -n 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir -p logs
date -Is > logs/start
./test19.sh protocol > logs/protocol.sha256
pids=()
for arm in c0 a1 a2; do
  ./test19.sh train "$arm" 0 > "logs/train-$arm.log" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
for gpu in 0 1; do
  ( for cohort in paper-puma full-m3; do ./test19.sh eval "$cohort" "$gpu" > "logs/eval-$cohort.gpu$gpu.log" 2>&1; done ) & pids+=($!)
done
rc=0
for p in "${pids[@]:3}"; do wait "$p" || rc=$?; done
./test19.sh summary > logs/summary.log 2>&1 || rc=$?
date -Is > logs/end
exit $rc
