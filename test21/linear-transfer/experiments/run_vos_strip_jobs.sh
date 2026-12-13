#!/usr/bin/env bash
# usage: run_vos_strip_jobs.sh GPU SHARD SHARDS
# Live Small -> Base+ J&F of the stripped linear maps (evaluator experiments_v5; earlier evaluator versions stay unchanged).
# One process per shard runs, case by case, in the same rollouts:
#   conv           control: conv3_mean + pointer_mean of 2026-11-08 (must reproduce the earlier Base+ case scores)
#   conv_strip     the same map family fitted without the no-object terms, applied with strip_translate
#   conv_strip_vm  conv_strip + the per-channel contrast gain of the stripped map
#   fc_trunk3      conv, conditioning spatial record rebuilt from Small's trunk feature through Base+'s memory encoder
# Cases as before: PUMaVOS 78 cases (switch 25/50/75%), M3-VOS 110 cases (--max-videos 81, switch 50%).
# Waits until the fit chain (run_sb_strip_fit.sh) has written the stripped maps and their gain (variance_gain_strip.json is
# its last file before the state-level evaluation). Cases whose file exists are skipped, so a rerun resumes.
W=/workspace/linear-transfer-large-20261108
N=$W/runs/sb-linear-20261113
cd "$W" && mkdir -p logs/sb
until [ -f "$N/variance_gain_strip.json" ]; do
  [ -f "$N/FIT_FAILED" ] && { echo "fit chain failed" >> logs/sb/done.txt; exit 1; }
  sleep 30
done
. /workspace/cmmt-design-review-20261104/env28.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES=$1 REVIEW_GPU_FRACTION=${FRACTION:-0.5} LIN_RUN=$N LIN_MAPPERS=$W/vos/mappers_fp32.pt \
  LIN_GAINS=$W/vos/variance_gain.pt LIN_STRIP_MAPPERS=$N/mappers_strip_fp32.pt LIN_STRIP_GAINS=$N/variance_gain_strip.pt \
  LIN_TARGET=base FEAT_MAPS=$W/runs/feat-path-base-20261109/feature_maps.pt
SH=(--shard "$2" --shards "$3")
C=lin:S2B:conv3_mean:pointer_mean:shared
M=(--method conv=$C --method conv_strip=strip:$C --method conv_strip_vm=strip:$C:vm --method fc_trunk3=fcond:trunk3:$C)
python experiments_v5/feat_vos_eval.py --dataset pumavos --tag base_pumavos_strip --fractions 0.25,0.5,0.75 "${SH[@]}" "${M[@]}" \
  > logs/sb/base_pumavos_strip_$2.log 2>&1
python experiments_v5/feat_vos_eval.py --dataset m3vos --tag base_m3vos_strip --max-videos 81 --fractions 0.5 "${SH[@]}" "${M[@]}" \
  > logs/sb/base_m3vos_strip_$2.log 2>&1
echo "strip shard $2 done" >> logs/sb/done.txt
