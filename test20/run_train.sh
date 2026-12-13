#!/usr/bin/env bash
# Train the unchanged Gemini design (sandbox_copy) for a queue of directions on one GPU.
# usage: bash run_train.sh <gpu> <dir> [<dir> ...]   e.g. tiny:small
set -uo pipefail
T=$(cd "$(dirname "$0")" && pwd)
gpu=$1; shift
export PATH="$HOME/sandbox-build/venv/bin:$PATH" PYTHONPATH="$T/sandbox_copy:$T/sandbox_copy/third_party/sam2"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=$gpu
cd "$T/sandbox_copy"
for d in "$@"; do
  out="$T/runs/train/${d/:/-to-}"
  [[ -s $out/DONE ]] && continue
  mkdir -p "$out"
  echo "$(date -Is) start $d gpu$gpu" >> "$T/runs/train/queue.log"
  python -u -m translators.mscale_regime.train --direction "$d" --out "$out" --device cuda:0 > "$out/train.log" 2>&1
  rc=$?
  echo "$(date -Is) end $d rc=$rc" >> "$T/runs/train/queue.log"
  [[ $rc == 0 ]] && date -Is > "$out/DONE"
done
