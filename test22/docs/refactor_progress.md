# Refactor progress

Branch `feat/translator-model-refactor`, worktree `/Users/rokpolar/Documents/종프2/vos-memory-translator-nonlinear-refactor`. Nothing is pushed. The main checkout (`vos-memory-translator-nonlinear`, branch `feat/split-model-state-cache`) is not touched.

How to run the tests (CPU):

```bash
cd /Users/rokpolar/Documents/종프2/vos-memory-translator-nonlinear-refactor
PYTHONPATH=src /private/tmp/claude-501/-Users-rokpolar-Documents---2/1ed797e1-fb40-469a-82aa-eb8921f369bc/scratchpad/testenv/bin/python -m pytest -q
```

That interpreter is a throwaway virtual environment in the session scratchpad. It borrows torch 2.10 from the existing `sdk-env` conda environment through a `.pth` file and adds only `pytest`. No existing environment was changed. If the scratchpad is gone, any Python 3.10+ with `torch>=2.4`, `numpy`, `Pillow` and `pytest>=8` works.

## Done

- Baseline before any change (commit `913e35b`): `198 passed, 4 skipped`. No test failed before the refactor.
- Read `docs/fable_model_alignment_prompt.md` and `docs/translator_design_literature_grounding.md`.
- Checked real states on gpu-server, CPU only, read only (`/workspace/states/{small,base_plus,large}/PUMaVOS/validation/pumavos_pimples_obj1_switch405.pt`): all three are spatial `[1,1,16,64,64,64]` bfloat16 and pointer `[1,1,16,256]` float32. Spatial RMS 1.03 / 0.76 / 1.39 and pointer RMS 0.25 / 0.58 / 0.62 for Small / Base+ / Large. Raw cosine between models is about 0.
- New citations checked by a helper and reviewed (see `docs/translator_model_design.md`, section "Citations").
- Design fixed (see `docs/refactor_decisions.md`).

- Step 1 committed: `7d80e59` removes `mlp_context` (helper agent, reviewed; `186 passed, 4 skipped`).
- Step 2 core written, not yet committed: `models/_stitched.py` (all parts), `residual_mlp.py`, `transformer.py`, `registry.py`, `affine.py`, exports, `state_training/{trainer,cli,smoke,evaluation}.py`, `translator_artifact.py`, `configs/state_training/residual_mlp.json`, `tests/test_stitched_models.py` (32 tests pass on their own).
- Docs written: `docs/translator_model_design.md`, `docs/refactor_decisions.md`.
- Checked on gpu-server that no nonlinear translator exists for a Large pair: `cmmt-design-review-20261104/runs/spatial/*` are all Small -> Base+, and the Large folders hold state extraction and closed-form maps only.
- Timed old and new models on GPU 0 (numbers in the design note).

- Step 3 committed: `d4ec72d` rebuilds both models (core by me, callers and old tests by a helper agent, reviewed; `182 passed, 4 skipped`).
- Step 4 committed: `5add87e` adds `docs/translator_model_design.md` and `docs/refactor_decisions.md`.
- Step 5 committed: `9f4feb3` updates `README.md`, `docs/state_training.md` and one label in `docs/architecture/cmmt-state-assembly-map.html` (helper agent, reviewed).
- Real-state smoke test for the three pairs ran on GPU 0 (results in the design note, section 4). The temporary files under `/tmp` on the server were removed.
- Step 6: `docs/refactor_morning_report.md` written.

- Design finish (2026-11-12, prompt `fable_next_steps_prompt.md`, no training): every citation re-checked and each source read for the point it is cited for; match labels corrected in `docs/translator_model_design.md`; new section 6 "What has no source, and how to say it"; `docs/paper_design_section_ko.md`; `docs/training_handover.md`; `configs/state_training/residual_mlp_matched.json`; `docs/design_finish_report.md`. No model change. Tests: `183 passed, 4 skipped`.
- For reading the local PDFs, `pypdf` was installed into the same scratch environment (the machine has no `pdftotext`).

- Paper check (2026-11-12, prompt `fable_paper_check_prompt.md` in the main checkout): 28 PDFs read for the cited points, pages added to `docs/translator_model_design.md` section 7; closest precedent found (Heo et al. 2026, KV-cache transfer within a model family); 17 numeric tests of the operators against the papers (`tests/test_operators_against_papers.py`); short state-level diagnostics on GPU 0 for the three pairs (`/workspace/design-check-20261112/`, two runs of about six minutes); report in `docs/paper_check_report.md`. No model change. Tests: `200 passed, 4 skipped`.
- Open proposals from that report, not applied: keep the linear maps at the ridge solution during state-loss training; match the per-channel scale of the output.

## In progress

- Nothing. The refactor task is complete as far as it could be carried without a training run.

## Next (for a later session or for you)

1. Review the decisions in `docs/refactor_decisions.md`, first D1, D8 and D9.
2. Merge your uncommitted data-loader work (`model_direction` in `state_training/data.py`) so that the Large pairs can be trained; this branch still accepts only Small -> Base+ there.
3. Fit ridge and train both models for the three pairs with `cmmt-state-training`.
4. Port the end-to-end fine-tuning code of the design review (`test14/code/review/train_e2e.py`) to the new model classes.
5. Decide whether to remove the legacy paired-experiment trainer or give it the ridge start (D16).

## Blocked or skipped

- No step was blocked. Not done because it was out of bounds for this task: real training, J&F evaluation, CUDA and multi-GPU runs of the trainer.
