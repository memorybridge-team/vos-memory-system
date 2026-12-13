#!/usr/bin/env bash
# Per-GPU J&F queue: this GPU half of the names, all six directions in order; waits for each direction training.
set -uo pipefail
T=$(cd "$(dirname "$0")" && pwd); g=$1
p=$(cat "$T/runs/train/gpu$g.pid"); while kill -0 "$p" 2>/dev/null; do sleep 60; done
for d in tiny-to-small tiny-to-base_plus tiny-to-large small-to-base_plus small-to-large base_plus-to-large; do
  if [[ ! -s $T/runs/train/$d/DONE ]]; then echo "$(date -Is) skip $d gpu$g: training not done" >> "$T/jf/logs/done.log"; continue; fi
  bash "$T/jf/run.sh" "$g" "$d"
done
date -Is > "$T/jf/QUEUE_DONE.gpu$g"
