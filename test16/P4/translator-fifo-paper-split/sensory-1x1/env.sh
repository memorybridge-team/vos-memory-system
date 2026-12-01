root=/workspace/cutie-p3-20261129
source /workspace/memory-resume-20261120/env.sh
export PYTHONPATH="$root/translator-fifo-paper-split:$root/expanded/full2017-external20/code:$root/upstream:$root/code:/workspace/cmmt-large-prep-20261103/source/src/vos_memory_inspector/_vendor:${PYTHONPATH:-}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
gpu0=GPU-0c560aa0-beab-2263-ebfa-6afec4e80208
gpu1=GPU-8c8eeb2a-6154-347a-e856-2837a62e6ad9
run_workers() {
    local program="$1" status=0 first second
    CUDA_VISIBLE_DEVICES="$gpu0" python3 -Bu "$program.py" --worker 0 >>"$program-0.log" 2>&1 &
    first=$!
    CUDA_VISIBLE_DEVICES="$gpu1" python3 -Bu "$program.py" --worker 1 >>"$program-1.log" 2>&1 &
    second=$!
    wait "$first" || status=1
    wait "$second" || status=1
    return "$status"
}
