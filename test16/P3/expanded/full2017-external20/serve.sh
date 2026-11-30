#!/usr/bin/env bash
# Start detached. Completed methods survive process failure and can be resumed.
set -Eeuo pipefail
root=/workspace/cutie-p3-20261129
cd "$root"
run="$root/expanded/full2017-external20"
exec 9>"$run/runner.lock"
flock -n 9 || { echo 'A runner already holds the lock'; exit 1; }
monitor=
download=
phase() { printf '%s\n' "$*" > "$run/phase.new"; mv "$run/phase.new" "$run/phase.txt"; }
finish() {
  rc=$?
  if [[ -n $monitor ]]; then kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; fi
  if (( rc != 0 )); then phase "failed: $(cat "$run/phase.txt") (exit $rc)"; fi
  python3 "$run/code/status.py" "$run"
  exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT TERM
phase preflight
# Previous research environment appends variables which can be unset.
set +u
source /workspace/memory-resume-20261120/env.sh
set -u
export PYTHONPATH="$root/upstream:$root/code:/workspace/cmmt-large-prep-20261103/source/src/vos_memory_inspector/_vendor:$PYTHONPATH"
export P3_GPU0_UUID=GPU-0c560aa0-beab-2263-ebfa-6afec4e80208
if [[ $(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader) != "$P3_GPU0_UUID" ]]; then
  echo "Physical GPU0 differs from the pinned device"; exit 1
fi
export CUDA_VISIBLE_DEVICES="$P3_GPU0_UUID"
printf '%s\n' "$$" > "$run/runner.pid"
# These detached children must not keep the runner's exclusive file lock.
(
  exec 9>&-
  while true; do python3 "$run/code/status.py" "$run"; sleep 600; done
) &
monitor=$!
(
  exec 9>&-
  for trial in 1 2 3; do
    if python3 -u "$run/code/fetch.py" "$run/assets" &&
      python3 -u "$run/code/prepare.py" davis "$run"; then exit 0; fi
    sleep 30
  done
  exit 1
) >>"$run/logs/davis-assets.log" 2>&1 &
download=$!
python3 "$run/code/prepare.py" external "$run"

evaluate() {
  local dataset=$1 data=$2 list=$3
  shift 3
  phase "$dataset $(basename "$list" .txt)"
  python3 -u "$run/code/run.py" --config "$root/upstream/cutie/config" --weights "$root/weights" \
    --out "$run/results" --dataset "$dataset" --rgb "$data/$1" --ann "$data/$2" --list "$list" 9>&-
}
lvos=/workspace/j700qtcgrg/CMMT/data/LVOSv2/extracted/valid
m3vos=/workspace/j700qtcgrg/CMMT/data/M3VOS-manual/data
head -n 1 "$run/manifests/lvos.txt" > "$run/manifests/initial-lvos.txt"
head -n 1 "$run/manifests/m3vos.txt" > "$run/manifests/initial-m3vos.txt"
evaluate lvos "$lvos" "$run/manifests/initial-lvos.txt" JPEGImages Annotations
evaluate m3vos "$m3vos" "$run/manifests/initial-m3vos.txt" JPEGImages Annotations
if kill -0 "$download" 2>/dev/null; then
  phase "DAVIS download in progress"
fi
wait "$download"
for split in val train; do
  evaluate "d17-$split" "$run/assets/davis2017" "$run/manifests/d17-$split.txt" JPEGImages/480p Annotations/480p
done
evaluate lvos "$lvos" "$run/manifests/lvos.txt" JPEGImages Annotations
evaluate m3vos "$m3vos" "$run/manifests/m3vos.txt" JPEGImages Annotations
phase auditing
python3 "$run/code/summarize.py" "$run/results" "$run/tables" --pilot "$root/fifo-cross-ablations"
python3 - "$run" <<'PY'
import json, sys
from pathlib import Path
audit = json.loads((Path(sys.argv[1])/"tables/audit.json").read_text())
if audit["completed_cases"] != 260 or audit["partial_cases"]:
    raise SystemExit(f"Incomplete evaluation: {audit}")
PY
phase completed
