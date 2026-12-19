#!/usr/bin/env bash
# Large -> Small Transformer Translator on the IEIE paper split: prepare, train, evaluate.
# Rerunning resumes: finished steps are skipped, training resumes from last.ckpt.
set -euo pipefail
W="$HOME/cmmt-large-to-small-ieie"
cd "$W"
. ./env.sh
export PYTHONPATH="$W/source/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
cli=vos_memory_inspector.state_training.cli
config="$W/source/configs/state_training/transformer.json"
D="$W/large-to-small"
args=(--index "$D/index.json" --config "$config")
field() { python3 -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1])).get(sys.argv[2]))' "$1" "$2"; }
step() { echo "$(date -Is) $*"; }

step preflight
if [[ ! -s "$D/data-preflight.json" ]] || ! field "$D/data-preflight.json" full_data_ready; then
    rc=0
    python3 -m "$cli" preflight "${args[@]}" --world-size 2 --output "$D/data-preflight.json" || rc=$?
    [[ $rc == 2 ]] && field "$D/data-preflight.json" full_data_ready
fi
step ridge
[[ -s "$D/ridge.pth" ]] || python3 -m "$cli" ridge-fit "${args[@]}" --preflight-report "$D/data-preflight.json" --output "$D/ridge.pth"
[[ -s "$D/launch-preflight.json" ]] || python3 -m "$cli" preflight "${args[@]}" --world-size 2 \
    --reuse-preflight "$D/data-preflight.json" --ridge-init "$D/ridge.pth" --output "$D/launch-preflight.json"
field "$D/launch-preflight.json" launch_ready

step train
if [[ ! -s "$D/train/COMPLETE.json" ]]; then
    resume=()
    [[ -s "$D/train/last.ckpt" ]] && resume=(--resume "$D/train/last.ckpt")
    CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run --standalone --nproc-per-node=2 -m "$cli" train \
        "${args[@]}" --ridge-init "$D/ridge.pth" --preflight-report "$D/launch-preflight.json" \
        --device cuda --output "$D/train" "${resume[@]}" 2>&1 | tee -a "$D/train.log"
    [[ -s "$D/train/COMPLETE.json" ]]
fi

step eval
E="$W/eval"
export PYTHONPATH="$E:$PYTHONPATH:/workspace/cmmt-design-review-20261104/pylibs"
export REVIEW_ROOT="$E" PAIR_ROOT="$D" CUDA_DEVICE_ORDER=PCI_BUS_ID TQDM_DISABLE=1 REVIEW_GPU_FRACTION=0.90
methods=(--method transformer=tf --method ridge=ridgenew --method direct=direct --method original_last_visible=orig_lastvis)
for dataset in pumavos vost; do
    fr=0.5; [[ $dataset == pumavos ]] && fr=0.25,0.5,0.75
    mkdir -p "$E/logs"
    pids=()
    for g in 0 1; do
        CUDA_VISIBLE_DEVICES=$g python3 -u "$E/unseen_eval.py" --dataset "$dataset" --tag "$dataset/large-to-small" \
            --fractions "$fr" --shard $g --shards 2 "${methods[@]}" >>"$E/logs/$dataset.gpu$g.log" 2>&1 &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p"; done
done
step done
