#!/usr/bin/env bash
set -eo pipefail
cd /workspace/cutie-p3-20261129
source /workspace/memory-resume-20261120/env.sh
export PYTHONPATH="$PWD/upstream:$PWD/code:$PYTHONPATH:/workspace/cmmt-large-prep-20261103/source/src/vos_memory_inspector/_vendor"
export CUDA_VISIBLE_DEVICES="$1"
shift
python3 -u expanded/code/run.py --config upstream/cutie/config --weights weights --out expanded/results "$@"
