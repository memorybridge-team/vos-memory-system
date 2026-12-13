#!/usr/bin/env bash
# Rebuild every J&F summary of the Small/Base+/Large closed-form run (gpu-server, env28 python).
# Joined design-review runs hold the earlier Base+ translators on the same cases.
W=/workspace/linear-transfer-large-20261108
R=/workspace/cmmt-design-review-20261104/runs/unseen
U=$W/vos/runs/unseen
cd "$W" && . /workspace/cmmt-design-review-20261104/env28.sh >/dev/null 2>&1
S="python experiments/summarize_linear_vos.py"
run() { [ -d "$U/$1/cases" ] && [ -n "$(ls "$U/$1/cases")" ] && echo "== $1 -> $2" && $S --run "$U/$1" "${@:3}" --output "vos/$2.json" | tail -1; }

# Large target
run large_pumavos summary_large_pumavos --join $R/large_pumavos \
  --methods small,base,target_ref,olv,direct,affine,affine_split,conv,conv_split --references base,small,olv
run large_m3vos summary_large_m3vos \
  --methods small,base,olv,direct,affine,affine_split,conv,conv_split --references base,small,olv --labels 50
run large_pumavos_diag summary_large_pumavos_diag --join $U/large_pumavos \
  --methods small,base,conv,sp_only,ptr_only,cond_only,recent_only --references base,conv
run large_pumavos_mix summary_large_pumavos_mix --join $U/large_pumavos_diag --join $U/large_pumavos \
  --methods small,base,recent_only,mix25,mix50,mix75,conv --references recent_only,base,conv
run large_pumavos_shape summary_large_pumavos_shape --join $U/large_pumavos_diag --join $U/large_pumavos \
  --methods small,base,recent_only,roll,noise,bias,conv --references recent_only,conv
run large_pumavos_gain summary_large_pumavos_gain --join $U/large_pumavos \
  --methods small,base,affine,affine_vm,conv,conv_vm,conv_split,conv_split_vm --references base,small,affine,conv,conv_split
run large_m3vos_gain summary_large_m3vos_gain --join $U/large_m3vos --labels 50 \
  --methods small,base,affine,affine_vm,conv,conv_vm,conv_split,conv_split_vm --references base,small,affine,conv,conv_split

# Base+ target, joined with the design review's translators on the same cases
BP="--join $R/pumavos --join $R/pumavos3 --join $R/pumavos4 --join $R/pumavos2"
BM="--join $R/m3vos --join $R/m3vos3 --join $R/m3vos4 --join $R/m3vos2"
BASE=small,base,olv,ridge,legacy,paper,e2e_ctx_f,e2e3_ctx_f,e2e3_ctx_pin5,affine,affine_split,conv,conv_split
run base_pumavos summary_base_pumavos $BP --methods $BASE,direct --references base,paper,small,conv
run base_m3vos summary_base_m3vos $BM --methods $BASE --references base,paper,small,conv --labels 50
run base_pumavos_gain summary_base_pumavos_gain --join $U/base_pumavos $BP \
  --methods small,base,paper,e2e3_ctx_f,affine,affine_vm,conv,conv_vm,conv_split,conv_split_vm --references base,paper,e2e3_ctx_f,affine,conv,conv_split
run base_m3vos_gain summary_base_m3vos_gain --join $U/base_m3vos $BM --labels 50 \
  --methods small,base,paper,e2e3_ctx_f,affine,affine_vm,conv,conv_vm,conv_split,conv_split_vm --references base,paper,e2e3_ctx_f,affine,conv,conv_split
