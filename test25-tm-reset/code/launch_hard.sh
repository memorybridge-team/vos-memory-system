. /workspace/cmmt-large-prep-20261103/env.sh
export PYTHONPATH=/workspace/tm-reset-20261113/pylibs:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=0
cd /workspace/tm-reset-20261113
python code/run_experiment.py --out results_hard --stage stage --datasets PUMaVOS --per-dataset 24 --max-frames 1800
python code/run_experiment.py --out results_hard --stage stage --datasets M3-VOS VOST LVOS --per-dataset 15 --max-frames 1000
echo ALLDONE
