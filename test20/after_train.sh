#!/usr/bin/env bash
# Wait for both training queues, then J&F for all six directions (each direction: names split over GPU 0 and 1).
set -uo pipefail
T=$(cd "$(dirname "$0")" && pwd)
for g in 0 1; do p=$(cat "$T/runs/train/gpu$g.pid"); while kill -0 "$p" 2>/dev/null; do sleep 60; done; done
for d in tiny-to-small tiny-to-base_plus tiny-to-large small-to-base_plus small-to-large base_plus-to-large; do
  if [[ ! -s $T/runs/train/$d/DONE ]]; then echo "$(date -Is) skip $d: training not done" >> "$T/jf/logs/done.log"; continue; fi
  bash "$T/jf/run.sh" 0 "$d" & a=$!
  bash "$T/jf/run.sh" 1 "$d" & b=$!
  wait $a; wait $b
done
date -Is > "$T/jf/ALL_DONE"
