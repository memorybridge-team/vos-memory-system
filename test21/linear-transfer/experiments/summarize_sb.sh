#!/usr/bin/env bash
# Final J&F summaries of the Small -> Base+ strip run, joined with the earlier Base+ runs on the same cases (gpu-server, env28).
W=/workspace/linear-transfer-large-20261108
R=/workspace/cmmt-design-review-20261104/runs/unseen
U=$W/vos/runs/unseen
N=$W/runs/sb-linear-20261113
cd "$W" && . /workspace/cmmt-design-review-20261104/env28.sh >/dev/null 2>&1
S="python experiments/summarize_linear_vos.py"
REN="--rename base_pumavos:conv=conv_old"
M=small,base,olv,affine,conv_old,conv,conv_strip,conv_vm,conv_strip_vm,fc_trunk3,paper,tf,e2e3_ctx_f
REF=base,small,conv,paper,e2e3_ctx_f
$S --run $N/runs/unseen/base_pumavos_strip --join $U/base_pumavos --join $U/base_pumavos_gain --join $R/tfjf_pumavos --join $R/pumavos3 --join $R/pumavos4 \
  $REN --methods $M --references $REF --output $N/summary_sb_pumavos.json | tail -1
$S --run $N/runs/unseen/base_m3vos_strip --join $U/base_m3vos --join $U/base_m3vos_gain --join $R/tfjf_m3vos --join $R/m3vos3 --join $R/m3vos4 \
  --rename base_m3vos:conv=conv_old --methods $M --references $REF --labels 50 --output $N/summary_sb_m3vos.json | tail -1
