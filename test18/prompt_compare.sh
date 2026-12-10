#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export CMMT_REFERENCE_ROOT=${CMMT_REFERENCE_ROOT:-"$HOME/cmmt-six-direction-training"}
export REVIEW_ROOT="$CMMT_REFERENCE_ROOT/six-direction-jf-full.vzL8SW"
export PAIR_ROOT="$CMMT_REFERENCE_ROOT/small-to-large"
. "$CMMT_REFERENCE_ROOT/env.sh"
export PYTHONPATH="$REVIEW_ROOT:$CMMT_REFERENCE_ROOT/source/src:$PYTHONPATH:/workspace/cmmt-design-review-20261104/pylibs"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID TQDM_DISABLE=1
out=runs/prompt-compare
mkdir -p "$out"
exec 9>"$out/.supervisor.lock"
flock -n 9
date -Is > "$out/start"
CUDA_VISIBLE_DEVICES=GPU-0c560aa0-beab-2263-ebfa-6afec4e80208 python3 -u prompt_compare.py run > "$out/gpu0.log" 2>&1 &
a=$!
CUDA_VISIBLE_DEVICES=GPU-8c8eeb2a-6154-347a-e856-2837a62e6ad9 python3 -u prompt_compare.py run > "$out/gpu1.log" 2>&1 &
b=$!
ar=0
br=0
wait "$a" || ar=$?
wait "$b" || br=$?
printf '%s\n' "$ar" > "$out/gpu0.exit"
printf '%s\n' "$br" > "$out/gpu1.exit"
if ((ar || br)); then exit 1; fi
rc=0
CUDA_VISIBLE_DEVICES="" python3 -u prompt_compare.py summary > "$out/summary.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$out/summary.exit"
date -Is > "$out/end"
exit "$rc"
