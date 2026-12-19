. /workspace/cmmt-large-prep-20261103/env.sh
export PYTHONPATH=/workspace/tm-reset-20261113/pylibs:$PYTHONPATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=1
cd /workspace/tm-reset-20261113
python code/run_experiment.py --out results_hard_b --stage stage_b --datasets LVOS --per-dataset 15 --max-frames 1000
echo ALLDONE
