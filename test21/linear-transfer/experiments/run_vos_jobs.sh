#!/usr/bin/env bash
# usage: run_vos_jobs.sh GPU SHARD SHARDS
# Live J&F of closed-form linear maps on gpu-server, one shard of every job, Large target first.
# Spatial/pointer variants of the "conv" rows come from development selection: SPATIAL_L POINTER_L
# SPATIAL_B POINTER_B must be exported by the caller.
. /workspace/cmmt-design-review-20261104/env28.sh >/dev/null 2>&1
W=/workspace/linear-transfer-large-20261108
cd "$W" && mkdir -p logs/vos
export CUDA_VISIBLE_DEVICES=$1 REVIEW_GPU_FRACTION=0.3 LIN_RUN=$W/vos LIN_MAPPERS=$W/vos/mappers_fp32.pt
SH=(--shard "$2" --shards "$3")
split() { echo "$1:cond,$1:rest,$1:cond,$1:rest"; }

AL=lin:S2L:affine:affine
CL=lin:S2L:$SPATIAL_L:$POINTER_L
LM=(--method affine=$AL:shared --method affine_split=$(split $AL) --method conv=$CL:shared --method conv_split=$(split $CL))
AB=lin:S2B:affine:affine
CB=lin:S2B:$SPATIAL_B:$POINTER_B
BM=(--method affine=$AB:shared --method affine_split=$(split $AB) --method conv=$CB:shared --method conv_split=$(split $CB) --method paper=paper)

LIN_TARGET=large python experiments/large_vos_eval.py --dataset pumavos --tag large_pumavos --fractions 0.25,0.5,0.75 "${SH[@]}" \
  --method target_ref=target --method direct=direct "${LM[@]}" --method olv=orig_lastvis > logs/vos/large_pumavos_$2.log 2>&1
LIN_TARGET=large python experiments/large_vos_eval.py --dataset m3vos --tag large_m3vos --max-videos 81 --fractions 0.5 "${SH[@]}" \
  --method direct=direct "${LM[@]}" --method olv=orig_lastvis > logs/vos/large_m3vos_$2.log 2>&1
LIN_TARGET=base python experiments/large_vos_eval.py --dataset pumavos --tag base_pumavos --fractions 0.25,0.5,0.75 "${SH[@]}" \
  "${BM[@]}" > logs/vos/base_pumavos_$2.log 2>&1
LIN_TARGET=base python experiments/large_vos_eval.py --dataset m3vos --tag base_m3vos --max-videos 81 --fractions 0.5 "${SH[@]}" \
  "${BM[@]}" > logs/vos/base_m3vos_$2.log 2>&1
echo "shard $2 done" >> logs/vos/done.txt
