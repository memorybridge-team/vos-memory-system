#!/usr/bin/env bash
# Component diagnostic on the PUMaVOS videos where the conv map lost most J&F (Large target).
# Each method replaces part of the translated state with the Large state itself (oracle, diagnostic only):
#   sp_only     translated spatial, Large pointers      ptr_only     Large spatial, translated pointers
#   cond_only   translated conditioning record only     recent_only  translated recent records only
W=/workspace/linear-transfer-large-20261108
cd "$W" && mkdir -p logs/vos
. /workspace/cmmt-design-review-20261104/env28.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES=0 REVIEW_GPU_FRACTION=0.3 LIN_RUN=$W/vos LIN_MAPPERS=$W/vos/mappers_fp32.pt LIN_GAINS=$W/vos/variance_gain.pt LIN_TARGET=large
C=lin:S2L:conv3_mean:pointer_mean:shared
python experiments_v2/large_vos_eval.py --dataset pumavos --tag large_pumavos_diag --fractions 0.25,0.5,0.75 \
  --names vlog,half_face_2,eye_area,nails,half_face_1,dog_tail,guitar \
  --method sp_only=$C,$C,target,target --method ptr_only=target,target,$C,$C \
  --method cond_only=$C,target,$C,target --method recent_only=target,$C,target,$C > logs/vos/large_pumavos_diag.log 2>&1
echo "diag done" >> logs/vos/done.txt
