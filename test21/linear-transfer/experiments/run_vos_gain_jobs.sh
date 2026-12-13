#!/usr/bin/env bash
# usage: run_vos_gain_jobs.sh GPU SHARD SHARDS
# Second J&F round: variance-matched contrast gain (variance_gain.py, fit data only) on the
# development-selected maps. Waits for the same shard of run_vos_jobs.sh to finish first.
# Uses experiments_v2/large_vos_eval.py (gain-enabled); round 1 keeps its original evaluator file.
W=/workspace/linear-transfer-large-20261108
cd "$W" && mkdir -p logs/vos
until grep -qx "shard $2 done" logs/vos/done.txt 2>/dev/null; do sleep 60; done
. /workspace/cmmt-design-review-20261104/env28.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES=$1 REVIEW_GPU_FRACTION=0.3 LIN_RUN=$W/vos LIN_MAPPERS=$W/vos/mappers_fp32.pt LIN_GAINS=$W/vos/variance_gain.pt
SH=(--shard "$2" --shards "$3")
splitg() { echo "$1:cond:$2,$1:rest:$2,$1:cond:$2,$1:rest:$2"; }
for T in large base; do
  if [ $T = large ]; then P=S2L; else P=S2B; fi
  C=lin:$P:conv3_mean:pointer_mean
  M=(--method conv_vm=$C:shared:vm --method conv_split_vm=$(splitg $C vm) --method affine_vm=lin:$P:affine:affine:shared:vm)
  LIN_TARGET=$T python experiments_v2/large_vos_eval.py --dataset pumavos --tag ${T}_pumavos_gain --fractions 0.25,0.5,0.75 \
    "${SH[@]}" "${M[@]}" > logs/vos/${T}_pumavos_gain_$2.log 2>&1
  LIN_TARGET=$T python experiments_v2/large_vos_eval.py --dataset m3vos --tag ${T}_m3vos_gain --max-videos 81 --fractions 0.5 \
    "${SH[@]}" "${M[@]}" > logs/vos/${T}_m3vos_gain_$2.log 2>&1
done
echo "gain shard $2 done" >> logs/vos/done.txt
