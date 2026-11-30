#!/usr/bin/env bash
set -eu
cd /workspace/cutie-p3-20261129/expanded/memory-benefit
exec 7>monitor.lock
flock -n 7 || exit 0
while true; do
  phase=$(cat phase.txt)
  count=0
  if [[ -d results ]]; then count=$(find results -name '*.json' -type f | wc -l); fi
  printf '%s\t%s\t%s\n' "$(date -Iseconds)" "$phase" "$count" >> monitor.tsv
  case "$phase" in completed|failed*) break;; esac
  sleep 600
done
