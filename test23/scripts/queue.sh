#!/usr/bin/env bash
# Larger -> smaller translators on the IEIE paper split, one direction after another.
#   bash queue.sh prepare   CPU only: index, preflight, ridge for every direction (writes <dir>/READY)
#   bash queue.sh run       GPU: train then evaluate each direction as soon as it is READY (writes <dir>/DONE)
# Rerunning resumes: finished steps are skipped and training resumes from last.ckpt.
set -euo pipefail
W="$HOME/cmmt-large-to-small-ieie"
cd "$W"
. ./env.sh
export PYTHONPATH="$W/source/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
cli=vos_memory_inspector.state_training.cli
config="$W/source/configs/state_training/transformer.json"
FWD="$HOME/cmmt-six-direction-training"
DIRS=(large-to-base_plus base_plus-to-small large-to-tiny base_plus-to-tiny small-to-tiny)
field() { python3 -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1])).get(sys.argv[2]))' "$1" "$2"; }
log() { echo "$(date -Is) $*"; }

prepare_one() {
    local d=$1 D="$W/$1"
    local src=${d%%-to-*} tgt=${d##*-to-}
    local -a args=(--index "$D/index.json" --config "$config")
    log "$d prepare"
    [[ -s "$D/index.json" ]] || python3 build_reverse_index.py --forward-index "$FWD/$tgt-to-$src/index.json" \
        --ieie-split ieie-split --output "$D/index.json" --direction "$d"
    if [[ ! -s "$D/data-preflight.json" ]] || ! field "$D/data-preflight.json" full_data_ready; then
        local rc=0
        python3 -m "$cli" preflight "${args[@]}" --world-size 2 --output "$D/data-preflight.json" || rc=$?
        [[ $rc == 2 ]] || { log "$d preflight exit $rc"; return 1; }
        field "$D/data-preflight.json" full_data_ready
    fi
    [[ -s "$D/ridge.pth" ]] || python3 -m "$cli" ridge-fit "${args[@]}" --preflight-report "$D/data-preflight.json" --output "$D/ridge.pth"
    [[ -s "$D/launch-preflight.json" ]] || python3 -m "$cli" preflight "${args[@]}" --world-size 2 \
        --reuse-preflight "$D/data-preflight.json" --ridge-init "$D/ridge.pth" --output "$D/launch-preflight.json"
    field "$D/launch-preflight.json" launch_ready
    touch "$D/READY"
    log "$d ready"
}

train_one() {
    local d=$1 D="$W/$1"
    log "$d train"
    [[ -s "$D/train/COMPLETE.json" ]] && return
    local -a resume=()
    [[ -s "$D/train/last.ckpt" ]] && resume=(--resume "$D/train/last.ckpt")
    CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run --standalone --nproc-per-node=2 -m "$cli" train \
        --index "$D/index.json" --config "$config" --ridge-init "$D/ridge.pth" \
        --preflight-report "$D/launch-preflight.json" --device cuda --output "$D/train" "${resume[@]}" 2>&1 | tee -a "$D/train.log"
    [[ -s "$D/train/COMPLETE.json" ]]
}

eval_one() {
    local d=$1 D="$W/$1" E="$W/eval"
    log "$d eval"
    local -a methods=(--method transformer=tf --method ridge=ridgenew --method direct=direct --method original_last_visible=orig_lastvis)
    for dataset in pumavos vost; do
        local fr=0.5; [[ $dataset == pumavos ]] && fr=0.25,0.5,0.75
        mkdir -p "$E/logs"
        local -a pids=()
        for g in 0 1; do
            ( export PYTHONPATH="$E:$PYTHONPATH:/workspace/cmmt-design-review-20261104/pylibs" REVIEW_ROOT="$E" PAIR_ROOT="$D" \
                     CUDA_DEVICE_ORDER=PCI_BUS_ID TQDM_DISABLE=1 REVIEW_GPU_FRACTION=0.90 CUDA_VISIBLE_DEVICES=$g
              python3 -u "$E/unseen_eval.py" --dataset "$dataset" --tag "$dataset/$d" --fractions "$fr" \
                  --shard $g --shards 2 "${methods[@]}" >>"$E/logs/$d.$dataset.gpu$g.log" 2>&1 ) &
            pids+=($!)
        done
        local bad=0
        for p in "${pids[@]}"; do wait "$p" || bad=1; done
        [[ $bad == 0 ]] || { log "$d eval $dataset failed; rerun to resume"; return 1; }
    done
    python3 summarize_l2s.py eval/runs/unseen "$d"
}

case ${1:-} in
    prepare)
        trap 'rc=$?; [[ $rc == 0 ]] || touch "$W/prepare.failed"; echo "$(date -Is) $rc" > "$W/prepare.exit"' EXIT
        for d in "${DIRS[@]}"; do [[ -e "$W/$d/READY" ]] || prepare_one "$d"; done ;;
    run)
        trap 'rc=$?; echo "$(date -Is) $rc" > "$W/queue.exit"' EXIT
        for d in "${DIRS[@]}"; do
            while [[ ! -e "$W/$d/READY" ]]; do
                [[ -e "$W/prepare.failed" ]] && { log "prepare failed"; exit 1; }
                sleep 30
            done
            [[ -e "$W/$d/DONE" ]] && continue
            train_one "$d"
            eval_one "$d" | tee "$W/$d/summary.txt"
            touch "$W/$d/DONE"
            log "$d done"
        done ;;
    *) echo "usage: bash queue.sh {prepare|run}" >&2; exit 2 ;;
esac
