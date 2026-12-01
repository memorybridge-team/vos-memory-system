#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=/workspace/cutie-p3-20261129
exec 7>job.lock
flock -n 7
exec 8>"$root/p6-fifo-v1/run.lock"
flock 8
source /workspace/memory-resume-20261120/env.sh
export PYTHONPATH="$root/expanded/full2017-external20/code:$root/upstream:$root/code:/workspace/cmmt-large-prep-20261103/source/src/vos_memory_inspector/_vendor:${PYTHONPATH:-}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
gpu0=GPU-0c560aa0-beab-2263-ebfa-6afec4e80208
gpu1=GPU-8c8eeb2a-6154-347a-e856-2837a62e6ad9
# Both are PCIe devices. Use the host transport supported by this machine.
export NCCL_P2P_DISABLE=1
phase() { printf '%s\n' "$1" > phase.tmp && mv phase.tmp phase.txt; }
trap 'phase "failed at line $LINENO"' ERR
if [[ "${1:-}" == smoke-train ]]; then
    CUDA_VISIBLE_DEVICES="$gpu0,$gpu1" python3 -B -m torch.distributed.run --standalone --nproc-per-node=2 fit.py --smoke
    exit
fi
phase collecting
CUDA_VISIBLE_DEVICES="$gpu0" python3 -Bu collect.py --worker 0 >>collect-0.log 2>&1 &
worker0=$!
CUDA_VISIBLE_DEVICES="$gpu1" python3 -Bu collect.py --worker 1 >>collect-1.log 2>&1 &
worker1=$!
status=0
wait "$worker0" || status=1
wait "$worker1" || status=1
[[ "$status" == 0 ]]
phase training
CUDA_VISIBLE_DEVICES="$gpu0,$gpu1" python3 -B -m torch.distributed.run --standalone --nproc-per-node=2 fit.py
phase completed
