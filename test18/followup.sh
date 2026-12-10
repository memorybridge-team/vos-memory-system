#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
root=$(pwd -P)
export CMMT_REFERENCE_ROOT=${CMMT_REFERENCE_ROOT:-"$HOME/cmmt-six-direction-training"}
export REVIEW_ROOT="$CMMT_REFERENCE_ROOT/six-direction-jf-full.vzL8SW"
export PAIR_ROOT="$CMMT_REFERENCE_ROOT/small-to-large"
. "$CMMT_REFERENCE_ROOT/env.sh"
export PYTHONPATH="$REVIEW_ROOT:$CMMT_REFERENCE_ROOT/source/src:$PYTHONPATH:/workspace/cmmt-design-review-20261104/pylibs"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID TQDM_DISABLE=1
export CUDA_VISIBLE_DEVICES="${TEST18_GPU:-GPU-0c560aa0-beab-2263-ebfa-6afec4e80208}"
export XDG_CACHE_HOME="$root/.cache" TORCH_HOME="$root/.cache/torch" CUDA_CACHE_PATH="$root/.cache/cuda"
if [ "${1:-}" = check ]; then
    exec python3 -u check_followups.py
fi
exec python3 -u followup.py "$@"
