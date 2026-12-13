#!/usr/bin/env bash
# Run from a checkout on gpu-server. The preparation modes never start training.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
root=${CMMT_RUN_ROOT:-"$HOME/cmmt-six-direction-training"}
reference=${CMMT_REFERENCE_INDEX:-/workspace/j700qtcgrg/CMMT-official-isolated/official-20261005T012256KST/index/raw_index.json}
catalog=${CMMT_STATE_CATALOG:-/workspace/states/indexes/catalog.json}
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
python=${CMMT_PYTHON:-python3}
cli=vos_memory_inspector.state_training.cli
config="$repo/configs/state_training/transformer.json"
world=2
directions=(tiny-to-small tiny-to-base_plus tiny-to-large small-to-base_plus small-to-large base_plus-to-large)

usage() {
    echo "Usage: $0 indexes | prepare [direction] | train [direction]" >&2
    exit 2
}

check_direction() {
    local name
    for name in "${directions[@]}"; do
        if [[ $1 == "$name" ]]; then return; fi
    done
    usage
}

indexes() {
    "$python" -m "$cli" prepare-indexes --index "$reference" --catalog "$catalog" --output "$root"
}

preflight_field() {
    "$python" -c 'import json, sys; sys.exit(not json.load(open(sys.argv[1])).get(sys.argv[2]))' "$1" "$2"
}

prepare() (
    local dir="$root/$1"
    local -a args=(--index "$dir/index.json" --config "$config")
    exec 9>"$dir/.prepare.lock"
    flock 9
    if [[ ! -s "$dir/data-preflight.json" ]] || ! preflight_field "$dir/data-preflight.json" full_data_ready; then
        local status=0
        "$python" -m "$cli" preflight "${args[@]}" --world-size "$world" \
            --output "$dir/data-preflight.json" || status=$?
        # Exit 2 is expected when the data is valid and Ridge has yet to be fit.
        if [[ $status != 2 ]] || ! preflight_field "$dir/data-preflight.json" full_data_ready; then
            return 1
        fi
    fi
    if [[ ! -s "$dir/ridge.pth" ]]; then
        "$python" -m "$cli" ridge-fit "${args[@]}" --preflight-report "$dir/data-preflight.json" \
            --output "$dir/ridge.pth"
    fi
    "$python" -m "$cli" preflight "${args[@]}" --world-size "$world" \
        --reuse-preflight "$dir/data-preflight.json" --ridge-init "$dir/ridge.pth" \
        --output "$dir/launch-preflight.json"
)

train() {
    local dir="$root/$1"
    local -a resume=()
    preflight_field "$dir/launch-preflight.json" launch_ready
    if [[ -s "$dir/train/COMPLETE.json" ]]; then
        echo "Training already complete for $1"
        return
    fi
    if [[ -s "$dir/train/last.ckpt" ]]; then
        resume=(--resume "$dir/train/last.ckpt")
    fi
    "$python" -m torch.distributed.run --standalone --nproc-per-node="$world" -m "$cli" train \
        --index "$dir/index.json" --config "$config" --ridge-init "$dir/ridge.pth" \
        --preflight-report "$dir/launch-preflight.json" --device cuda --output "$dir/train" "${resume[@]}" \
        2>&1 | tee -a "$dir/train.log"
}

case ${1:-} in
    indexes) [[ $# == 1 ]] || usage; indexes ;;
    prepare)
        [[ $# -le 2 ]] || usage
        if [[ $# == 2 ]]; then
            check_direction "$2"
            [[ -s "$root/$2/index.json" ]] || indexes
            prepare "$2"
        else
            indexes
            for direction in "${directions[@]}"; do prepare "$direction"; done
        fi
        ;;
    train)
        [[ $# -le 2 ]] || usage
        if [[ $# == 2 ]]; then
            check_direction "$2"
            train "$2"
        else
            for direction in "${directions[@]}"; do
                preflight_field "$root/$direction/launch-preflight.json" launch_ready
            done
            for direction in "${directions[@]}"; do train "$direction"; done
        fi
        ;;
    *) usage ;;
esac
