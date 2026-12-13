#!/usr/bin/env bash
# After GPU1 shard 3 finishes, help GPU0 shards 0-2 from the other end (directions in reverse).
# Finished case files are skipped by unseen_eval, so overlap only costs at most an in-flight case.
set -uo pipefail
T=$(cd "$(dirname "$0")" && pwd)
while [[ ! -s $T/jf/QUEUE2_DONE.s3 ]]; do sleep 60; done
for d in base_plus-to-large small-to-large small-to-base_plus; do
  for s in 0 1 2; do
    bash "$T/jf/run_shard.sh" 1 "$s" 4 "$d"
  done
done
date -Is > "$T/jf/HELPER_DONE"
