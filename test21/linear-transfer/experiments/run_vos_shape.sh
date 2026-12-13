#!/usr/bin/env bash
# Does the form of the conditioning record's error matter, or only its size? (oracle diagnostic)
# Same 27 PUMaVOS cases as run_vos_diag.sh and run_vos_mix.sh. Recent records and all pointers stay
# translated (conv map). The conditioning spatial record is Large's own plus the conv map's error,
# changed in form: rolled by half the map (roll: same statistics, not aligned with the scene),
# Gaussian with the same per-channel mean square (noise), or only its per-channel spatial mean (bias).
# Compare with recent_only (no error on that record) and conv (the error as is). GPU 1, one process.
W=/workspace/linear-transfer-large-20261108
cd "$W" && mkdir -p logs/vos
. /workspace/cmmt-design-review-20261104/env28.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES=1 REVIEW_GPU_FRACTION=0.3 LIN_RUN=$W/vos LIN_MAPPERS=$W/vos/mappers_fp32.pt LIN_GAINS=$W/vos/variance_gain.pt LIN_TARGET=large
C=lin:S2L:conv3_mean:pointer_mean:shared
python experiments_v4/large_vos_eval.py --dataset pumavos --tag large_pumavos_shape --fractions 0.25,0.5,0.75 \
  --names vlog,half_face_2,eye_area,nails,half_face_1,dog_tail,guitar \
  --method roll=roll:$C,$C,$C,$C --method noise=noise:$C,$C,$C,$C \
  --method bias=bias:$C,$C,$C,$C > logs/vos/large_pumavos_shape.log 2>&1
echo "shape done" >> logs/vos/done.txt
