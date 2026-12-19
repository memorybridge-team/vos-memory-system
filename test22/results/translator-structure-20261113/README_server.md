# Structure study (2026-11-13), Small -> Base+

Server copies of the scripts used for the mask-path study. They run on gpu-server inside
`/workspace/translator-structure-20261113/` next to the design-review evaluator (`jf_eval.py`,
`unseen_eval.py`) and the end-to-end trainer (`train_e2e_stitched.py`), which are not in this repository.

- `fit_gains.py`: per-channel output std of a translator against the target (moment-matching check).
- `struct_eval.py`: J&F evaluator with oracle sources (`reenc`: Base+ re-encodes Small's own masks; needs past
  RGB, upper bound only) and `model:<key>` for translators that take Small's masks.
- `gen_mask_data.py`: training cases with Small's records, stored masks and the `reenc` targets.
- `train_e2e_mask.py`: end-to-end fine-tuning toward Base+ reading Small's track; `--arm mask` uses
  `models/mask_conditioned.py`, `--arm plain` is the control without the mask path.
- `main_pipeline.sh`: the pipeline as launched on 2026-11-13; stopped at 10:10 KST when the user asked for design
  only (7 of 26 PUMaVOS oracle cases were done, nothing was trained).
- `fit_contrast_gain.py`: closed-form per-channel gain for `models/contrast_gain.py` (fit split only, CPU).
- `within_ratio.py`: within-record spread of ridge / tf / ftt outputs against the target (CPU, read-only).
- `sum_struct.py`: paired, video-bootstrapped J&F against `ftt`, Base+ alone and Small alone.
- `run_later.sh`: the exact steps to train and evaluate the three candidates later (not run).

Copy this folder to `/workspace/translator-structure-20261113/jf/code/` (and `sum_struct.py` one level up),
and `src/` to `/workspace/translator-structure-20261113/source/src`, before `run_later.sh`.
