#!/usr/bin/env bash
# test19: direction A (train the conditioning record harder), Small -> Large.
#   ./test19.sh setup                 copy and patch trainer/evaluator (once)
#   ./test19.sh smoke <arm> <gpu>     a few steps + short validation into runs/smoke-<arm>
#   ./test19.sh train <arm> <gpu>     full 3-epoch fine-tune into runs/<arm>
#   ./test19.sh eval <cohort> <gpu>   J&F for c0,a1,a2 on paper-puma or full-m3 (this GPU's names file)
#   ./test19.sh attention <gpu> smoke|run [--worker N --workers K]   attention-share diagnostic
#   ./test19.sh summary
set -eo pipefail
cd "$(dirname "$0")"
root=$(pwd -P)
run=$HOME/cmmt-six-direction-training
. "$run/env.sh"
export REVIEW_ROOT="$root" PAIR_ROOT="$run/small-to-large"
export PYTHONPATH="$root:$root/source/src:$PYTHONPATH:/workspace/cmmt-design-review-20261104/pylibs"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID TQDM_DISABLE=1 REVIEW_GPU_FRACTION=.9
export TEST19_PARENT_SHA256=7362501a6c110c1cb8f6da08d8f7418abf423cc15c94409cae8c51720f7214ec
export XDG_CACHE_HOME="$root/.cache" TORCH_HOME="$root/.cache/torch" CUDA_CACHE_PATH="$root/.cache/cuda"
gpu() { case $1 in 0) echo GPU-0c560aa0-beab-2263-ebfa-6afec4e80208 ;; 1) echo GPU-8c8eeb2a-6154-347a-e856-2837a62e6ad9 ;; *) echo "bad gpu $1" >&2; exit 2 ;; esac; }
train() {  # arm gpu config output
  export TEST19_ARM=$1 CUDA_VISIBLE_DEVICES=$(gpu "$2")
  mkdir -p "$(dirname "$4")"
  python3 -u -m vos_memory_inspector.state_training.cli train --index "$PAIR_ROOT/index.json" \
    --ridge-init "$PAIR_ROOT/ridge.pth" --preflight-report "$PAIR_ROOT/launch-preflight.json" \
    --config "$3" --device cuda --output "$4"
}
case ${1:-} in
  setup) python3 setup.py ;;
  smoke) TEST19_SMOKE_STEPS=${TEST19_SMOKE_STEPS:-20} train "$2" "$3" smoke.json "$root/runs/smoke-$2/train" ;;
  train) train "$2" "$3" finetune.json "$root/runs/$2/train" ;;
  eval)
    cohort=$2; export CUDA_VISIBLE_DEVICES=$(gpu "$3")
    dataset=m3vos; fractions=0.5
    if [[ $cohort == paper-puma ]]; then dataset=pumavos; fractions=0.25,0.5,0.75; fi
    python3 -u unseen_eval.py --dataset "$dataset" --tag "$cohort/small-to-large" \
      --names "$(cat "$cohort.gpu$3.names")" --fractions "$fractions" \
      --method c0=arm_c0 --method a1=arm_a1 --method a2=arm_a2 ;;
  attention) export CUDA_VISIBLE_DEVICES=$(gpu "$2"); shift 2; python3 -u attention_share.py "$@" ;;
  protocol) python3 -u summary.py protocol ;;
  summary) python3 -u summary.py ;;
  *) sed -n 2,8p "$0" >&2; exit 2 ;;
esac
