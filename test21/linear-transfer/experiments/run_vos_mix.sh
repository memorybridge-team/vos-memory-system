#!/usr/bin/env bash
# Sensitivity of Large J&F to the error of the translated conditioning spatial record (oracle diagnostic).
# Same 7 PUMaVOS videos as run_vos_diag.sh. Recent records and all pointers stay translated (conv map);
# the conditioning spatial record is Large's own plus w times the conv map's error:
#   w = 0 equals recent_only, w = 1 equals conv (both from earlier runs). The conditioning record's
#   expected R^2 is about 1 - w^2 (1 - 0.72).
W=/workspace/linear-transfer-large-20261108
cd "$W" && mkdir -p logs/vos
. /workspace/cmmt-design-review-20261104/env28.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES=0 REVIEW_GPU_FRACTION=0.3 LIN_RUN=$W/vos LIN_MAPPERS=$W/vos/mappers_fp32.pt LIN_GAINS=$W/vos/variance_gain.pt LIN_TARGET=large
C=lin:S2L:conv3_mean:pointer_mean:shared
python experiments_v3/large_vos_eval.py --dataset pumavos --tag large_pumavos_mix --fractions 0.25,0.5,0.75 \
  --names vlog,half_face_2,eye_area,nails,half_face_1,dog_tail,guitar \
  --method mix25=mix:0.25:$C,$C,$C,$C --method mix50=mix:0.5:$C,$C,$C,$C \
  --method mix75=mix:0.75:$C,$C,$C,$C > logs/vos/large_pumavos_mix.log 2>&1
echo "mix done" >> logs/vos/done.txt
