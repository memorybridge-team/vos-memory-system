#!/usr/bin/env bash
set -eo pipefail
root=/workspace/cutie-p3-20261129
prev="$root/expanded/full2017-external20"
job="$root/expanded/memory-benefit"
cd "$job"
exec 8>queue.lock
flock -n 8 || exit 0
phase() { echo "$*" > phase.tmp; mv phase.tmp phase.txt; }
trap 'phase "failed (line $LINENO)"' ERR
phase waiting_for_full_P3
while [[ "$(cat "$prev/phase.txt")" != completed ]]; do sleep 30; done
exec 9>"$prev/runner.lock"
flock 9
[[ "$(cat "$prev/phase.txt")" == completed ]]
python3 - "$prev/tables/audit.json" <<'PY'
import sys,json
x=json.load(open(sys.argv[1]))
assert x["completed_cases"]==260 and x["partial_cases"]==[]
PY
source /workspace/memory-resume-20261120/env.sh
export CUDA_VISIBLE_DEVICES=GPU-0c560aa0-beab-2263-ebfa-6afec4e80208
[[ "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" == "$CUDA_VISIBLE_DEVICES" ]]
export PYTHONPATH="$prev/code:$root/upstream:$root/code:/workspace/cmmt-large-prep-20261103/source/src/vos_memory_inspector/_vendor:$PYTHONPATH"
phase running
for attempt in 1 2 3; do
  if python3 -u code/experiment.py; then break; fi
  if [[ $attempt == 3 ]]; then phase failed_experiment; exit 1; fi
  sleep 30
done
phase auditing
python3 code/report.py
phase completed
