#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=/workspace/cutie-p3-20261129
exec 7>job.lock
flock -n 7
exec 8>"$root/p6-fifo-v1/run.lock"
flock 8
source /workspace/memory-resume-20261120/env.sh
export CUDA_VISIBLE_DEVICES=GPU-0c560aa0-beab-2263-ebfa-6afec4e80208,GPU-8c8eeb2a-6154-347a-e856-2837a62e6ad9
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NCCL_P2P_DISABLE=1
python3 -Bu -m torch.distributed.run --standalone --nproc-per-node=2 continue_fit.py
