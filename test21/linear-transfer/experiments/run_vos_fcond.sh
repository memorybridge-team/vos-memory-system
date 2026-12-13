#!/usr/bin/env bash
# Feature-path conditioning record (feat_vos_eval.py, token fcond:) on the PUMaVOS videos where the conv map
# lost most J&F (the closed-form-slb diagnostic set: 9 objects x switches 25/50/75 = 27 cases), Large target.
# GPU 0 only, one process. conv and conv_vm run in the same process as paired controls.
#   conv       conv3_mean + pointer_mean (the J&F map)
#   conv_vm    the same + per-channel contrast gain (closed-form-slb section 7)
#   fc_feat3   conv, conditioning spatial record from Small's neck feature (3x3) -> Large memory encoder
#   fc_trunk3  conv, conditioning spatial record from Small's trunk feature -> Large memory encoder
# TAG, NAMES and FRACTIONS can be overridden (smoke runs). DATASET (default pumavos) and MAX_VIDEOS select
# another set. The M3-VOS cases of the earlier Large runs (large_m3vos, 110 cases on 81 videos) are
#   TAG=large_m3vos_fcond DATASET=m3vos NAMES=all FRACTIONS=0.5 MAX_VIDEOS=81
W=/workspace/linear-transfer-large-20261108
cd "$W" && mkdir -p logs/vos
. /workspace/cmmt-design-review-20261104/env28.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES=0 REVIEW_GPU_FRACTION=0.5 LIN_RUN=$W/vos LIN_MAPPERS=$W/vos/mappers_fp32.pt \
  LIN_GAINS=$W/vos/variance_gain.pt LIN_TARGET=large FEAT_MAPS=$W/runs/feat-path-20261109/feature_maps.pt
C=lin:S2L:conv3_mean:pointer_mean:shared
TAG=${TAG:-large_pumavos_fcond}
DATASET=${DATASET:-pumavos}
NAMES=${NAMES:-vlog,half_face_2,eye_area,nails,half_face_1,dog_tail,guitar}
FRACTIONS=${FRACTIONS:-0.25,0.5,0.75}
# NAMES=all runs every video of DATASET (the first MAX_VIDEOS if set); objects whose case file already
# exists under TAG are skipped. --names overrides --max-videos in the evaluator.
if [ "$NAMES" = all ]; then NAMEARG=(); else NAMEARG=(--names "$NAMES"); fi
if [ -n "${MAX_VIDEOS:-}" ]; then MAXARG=(--max-videos "$MAX_VIDEOS"); else MAXARG=(); fi
python experiments_v4/feat_vos_eval.py --dataset "$DATASET" --tag "$TAG" --fractions "$FRACTIONS" "${NAMEARG[@]}" "${MAXARG[@]}" \
  --method conv=$C --method conv_vm=$C:vm \
  --method fc_feat3=fcond:feat3:$C --method fc_trunk3=fcond:trunk3:$C > "logs/vos/$TAG.log" 2>&1
echo "$TAG exit $?" >> logs/vos/done.txt
