# Refactor morning report

## 요약 (한국어)

1. **한 일.** 두 번역기를 "선형 stitching layer(ridge 초기화) + Pre-LN Transformer 블록 1개" 구조로 다시 만들었습니다. MLP 모델은 그 블록에서 attention만 뺀 것이고, Transformer 모델은 attention을 넣은 것입니다. 포인터는 선형 map(ridge 초기화)입니다.
2. **두 모델의 차이는 정확히 한 가지(attention sublayer)입니다.** Transformer 모델이 MLP 모델을 포함하므로, 둘의 비교는 깨끗한 ablation입니다.
3. **모든 부품에 출처를 붙였습니다.** 코드 docstring과 `docs/translator_model_design.md`에 논문, 일치 강도, 정직한 서술 방법을 적었습니다. 출처가 없는 것 5가지는 "no precedent"로 따로 적었습니다.
4. `mlp_context`는 코드, registry, CLI, config, 테스트, README에서 삭제했습니다.
5. **제가 대신 정한 것**은 18가지이고, 모두 `docs/refactor_decisions.md`에 되돌리는 방법과 함께 있습니다. 가장 큰 것: 논문 서술 형태(D1), 포인터를 선형으로(D8), 옛 가중치 지원 중단(D9).
6. **깨지는 것.** 이전에 저장한 모든 가중치와 checkpoint(1차 학습, 논문 r2, 설계 검토 모델)는 이 브랜치에서 읽을 수 없습니다. 세 쌍 모두 다시 학습해야 합니다. 디스크의 파일은 건드리지 않았습니다.
7. **테스트.** 시작 전 198 passed / 4 skipped (실패 없음). 지금 182 passed / 4 skipped. CPU에서 실행했습니다.
8. **실제 state 확인.** gpu-server에서 Small, Base+, Large state 모양이 같음을 확인했습니다(공간 `[1,1,16,64,64,64]` bf16, 포인터 `[1,1,16,256]` fp32). 세 쌍 모두에서 새 모델이 실제 state로 300 update 동안 돌고 held-out 공간 오차가 ridge 시작점보다 내려갑니다(smoke test, 학습 아님).
9. **끝내지 못한 것.** 실제 학습과 J&F 평가는 하지 않았습니다. 새 구조에서 MLP와 Transformer 중 어느 쪽이 나은지는 아직 모릅니다.
10. **먼저 확인할 것 ①.** 이 브랜치의 data loader는 Small→Base+ 쌍만 받습니다(`state_training/data.py:143`). Large 쌍 학습에는 main checkout에 있는 커밋 안 된 작업(`model_direction`)이 필요합니다. 저는 그 파일을 건드리지 않았습니다.
11. **먼저 확인할 것 ②.** D1, D8, D9 결정과, "조정하지 않은 값"으로 적은 세 가지(블록 수 1, FFN 비율 4, 축소 비율 4)가 논문에 써도 되는 내용인지 봐 주세요.
12. **먼저 확인할 것 ③.** test14의 end-to-end fine-tuning 코드는 옛 모델 클래스를 씁니다. 새 모델에 맞게 옮겨야 합니다.
13. 아무것도 push하지 않았습니다. main checkout, `/workspace`, `1차 학습 종료` 폴더는 건드리지 않았습니다.

---

## 1. New structure of each model

Full table with sources: [`docs/translator_model_design.md`](translator_model_design.md). The labels below were corrected in the source check of 2026-11-12 (`docs/design_finish_report.md`); where this table and the design note differ, the design note is right. Code: `src/vos_memory_inspector/models/_stitched.py`.

```
Z     = S(M) = W M + b            stitching layer, same at every position; ridge start
Z     = Z + Attn(LN(Z))           Transformer model only
M_hat = Z + FFN(LN(Z))            both models
p_hat = A p + c                   linear pointer map; ridge start
```

| Part | Source | Match |
|---|---|---|
| Per-position linear stitching layer | Bansal et al. 2021; Csiszárik et al. 2021 (1x1 form); Lenc & Vedaldi 2015 (origin of the idea, no filter size stated) | Direct precedent (layer); close analogy (setting) |
| Ridge (least-squares) start, then training | Csiszárik et al. 2021 (frozen networks); Pan et al. 2023 (networks also updated) | Direct precedent |
| Residual sublayers on the stitched memory | He et al. 2016 | Direct (technique); **none** for the combination of a stitching layer with a trained block |
| Feed-forward sublayer 64 -> 256 -> 64, GELU | Vaswani et al. 2017; Dosovitskiy et al. 2021; as a cross-model map: Sariyildiz et al. 2024 (UNIC), Liu et al. 2024 (LLaVA-1.5) | Direct (form); close analogy (UNIC), loose analogy (LLaVA-1.5) |
| Pre-LN, LayerNorm | Dosovitskiy et al. 2021; Xiong et al. 2020; Ba et al. 2016 | Direct precedent |
| Zero start of each sublayer's last layer | Zhang et al. 2019 (Fixup); Goyal et al. 2017 | Direct precedent |
| Self-attention inside one record | Vaswani et al. 2017; within one stored memory map: Zhou et al. 2025 (EdgeTAM); motivation: Lin et al. 2022 | Direct (mechanism); close analogy (EdgeTAM); loose analogy (motivation) |
| Keys and values reduced 4x per axis | Wang et al. 2021 (PVT); ratio: Li et al. 2022 (MViTv2) | Direct (operator); loose analogy for the ratio 4, not tuned |
| One head at 64 channels | Wang et al. 2021 (PVT stage 1); SAM 2.1 config | Close analogy |
| Fixed sine position encoding on queries and keys | Carion et al. 2020 (DETR); SAM 2.1 config | Direct precedent |
| One block | Yang et al. 2024 | Close analogy; **none for the value** |
| No final LayerNorm | — | **None** (stated deviation) |
| Linear pointer map | Mikolov et al. 2013; Lähner & Moeller 2024 | Close analogy |
| Separate pointer head; one record at a time | follows from how SAM 2 builds a record (Ravi et al. 2025); Sariyildiz et al. 2024 (UNIC); Zhou et al. 2025 (EdgeTAM) | Follows from the model; close analogy |
| One structure for the three pairs | Pan et al. 2023 | Close analogy |

Sizes, counted from the code:

| Model | Spatial params | Pointer params | Total | Spatial MACs / record | GPU time, 7 records |
|---|---:|---:|---:|---:|---:|
| `residual_mlp` | 37,376 | 65,792 | 103,168 | 150,994,944 | 0.49 ms |
| `transformer` | 119,872 | 65,792 | 185,664 | 337,641,472 | 0.96 ms |
| `residual_mlp_matched` (control) | 119,936 | 65,792 | 185,728 | 486,539,264 | not timed |

Before: `residual_mlp` 279,488 (identity) or 349,440 (affine) parameters; `transformer` 457,216. The design review measured 79 ms for the anchor baseline on the same GPU, so the translator's cost stays negligible.

The two models differ in one component, the attention sublayer. The Transformer model has 3.2 times the spatial parameters of the MLP model, so the control preset `residual_mlp_matched` (feed-forward ratio 14) exists for the question "is it attention or size?". It cost one registry line.

## 2. What was removed, what breaks, what needs retraining

Removed:

- The `mlp_context` model: class, preset, CLI choice, config file, tests, README section.
- From the old models: the identity skip as the described form, the `skip_mode` option, the per-channel gate `alpha`, the 4x4 patch embedding, the 3x3 context convolution, bilinear upsampling, the learnable positional embedding, the second Transformer block, the four heads, the pointer MLP, the bilinear grid adapter.
- `SpatialTransformerConfig` (now `TranslatorConfig`), `SpatialMemoryTranslator`, `ResidualPointerTranslator`, and the helper functions `make_skip` and `initialize_skips`.
- Every ablation preset of the old structure (list in D12).
- CLI flags `--hidden-dim` and `--pointer-hidden-dim` (D17).

Breaks:

- **All saved weights.** Payload schemas `cmmt.residual_mlp_translator.v2/.v3` and `cmmt.spatial_context_transformer_translator.v1/.v2` are rejected with a clear error. This covers the first-run weights, the paper weights (`r2` epoch 26), every design-review model and every old checkpoint. They still load with commit `913e35b` or `main`. No file on disk was changed.
- **Training command order.** `cmmt-state-training train` now needs `--ridge-init` for both models: `preflight` -> `ridge-fit` -> `preflight --ridge-init` -> `train --ridge-init`.
- **Code that imports removed names** or passes `hidden_dim`, `pointer_hidden_dim`, `skip_mode`.
- **The end-to-end fine-tuning code of the design review** (`test14/code/review/train_e2e.py` in `vos-memory-system`) uses the old classes and old weights as its start. It is not in this repository and was not changed. It must be ported before the fine-tuning recipe can run on the new models.

Needs retraining: everything. Both models, for all three pairs, starting with a ridge fit per pair.

## 3. Decisions made for you

All in [`docs/refactor_decisions.md`](refactor_decisions.md), each with options, reason and undo steps.

| # | Decision | Easy to undo? |
|---|---|---|
| D1 | The paper form is "stitching layer, then residual sublayers on its output" | Revert the redesign commit |
| D2 | The nonlinear part is one standard Pre-LN Transformer block; MLP model = that block without attention | Revert |
| D3 | Feed-forward ratio 4 | Config value |
| D4 | One block | Config value |
| D5 | Spatial-reduction attention, ratio 4, one head | Config values |
| D6 | Fixed sine position encoding on queries and keys | Code change |
| D7 | Zero last layer of each sublayer; no gate | Code change |
| D8 | Linear pointer head | Code change |
| D9 | Old payloads are not supported | Revert, or use `913e35b` |
| D10 | The official trainer requires the ridge start | Two small edits |
| D11 | No grid resampling | Small edit |
| D12 | Old ablation presets removed; `residual_mlp_matched` added | One line per preset |
| D13 | Class and model names kept; new `TranslatorConfig` | Rename |
| D14 | No final LayerNorm | Not recommended |
| D15 | `mlp_context` left in two dated documents | Delete the lines |
| D16 | Legacy paired-experiment trainer adapted but not given a ridge start | Follow-up |
| D17 | Removed CLI flags and function parameters | Few lines |
| D18 | One distributed-training test re-conditioned | Restore the test |

Two that change what the paper can say: D1 (you describe a linear map plus a correction, not `M + MLP(M)`), and D8 (the pointer is a linear map, so the paper has no pointer MLP).

## 4. The six checks from the alignment prompt

| # | Check | What the code did before | Now |
|---|---|---|---|
| 1 | Which form the code implements | `residual_mlp` had `skip_mode` identity (default) or affine; `transformer` (`base`) was identity + gated branches; the affine skip existed for `residual_mlp` and `mlp_context` only. The review's `mlp` was `residual_mlp` with the affine skip (20,736 spatial parameters in `training_models.csv`) | One form for both models |
| 2 | Pointer head | Every preset of this repository used the pointer MLP. The "ridge pointer" of the review was a separate closed-form map in the review code (`ridge_pointer(device)` in `train_e2e.py`), not a part of these model classes | Linear map inside the model, ridge start, trainable |
| 3 | `e2e_tf` and `ridge_pointer: false` | In `train_e2e.py` (line 387) the flag means "translated records carry ridge pointers instead of **target** pointers" during fine-tuning. It is not "ridge versus MLP". `e2e_ctx` and `e2e_mlp` have no such key in their arguments and `e2e_tf` has `false`, so by the arguments all three round-2 models were trained under the same condition (target pointers), and round 3 used ridge pointers. The A-versus-B comparison did not mix pointer heads as far as the arguments show. I read the code and the table; I did not inspect the saved weights | — |
| 4 | Same structure for three pairs | Model code had nothing tied to a pair. The data loader does: `state_training/data.py:143` accepts only `('sam2.1-small', 'sam2.1-base-plus')`. Your uncommitted change in the main checkout replaces this with a `model_direction` entry | Model: pair-free, tested for three pairs. Data loader: unchanged on this branch |
| 5 | What exists for Large | On gpu-server, `cmmt-design-review-20261104/runs/spatial/*` are all Small -> Base+; `cmmt-large-*` hold state extraction; `linear-transfer-large-20261108` holds closed-form maps and the feature-path experiment. No nonlinear translator was ever trained for a Large pair | Unchanged |
| 6 | Identity start | Default was the identity (zero last layer or zero gate); ridge only with `skip_mode="affine"` | Ridge start for both models; identity only as a placeholder before `initialize_from_ridge` |

Real Large state versus the assumed shape: no difference. Checked on `/workspace/states/{small,base_plus,large}/PUMaVOS/validation/pumavos_pimples_obj1_switch405.pt`: spatial `[1,1,16,64,64,64]` bfloat16, pointer `[1,1,16,256]` float32 for all three. Scales differ (spatial RMS 1.03 / 0.76 / 1.39; pointer RMS 0.25 / 0.58 / 0.62), which the model handles without any constant.

## 5. Tests

Command and environment: see `docs/refactor_progress.md`. All runs on CPU, torch 2.10, Python 3.12.

| When | Result |
|---|---|
| Before any change (`913e35b`) | 198 passed, 4 skipped. **No test failed before the refactor.** |
| After removing `mlp_context` (`7d80e59`) | 186 passed, 4 skipped |
| After the redesign (`d4ec72d`) | 182 passed, 4 skipped |
| After the design finish of 2026-11-12 (one test added for the trainer configs) | 183 passed, 4 skipped |

The 4 skips are tests that need CUDA or a newer torch API; they were skipped before as well.

New tests (`tests/test_stitched_models.py`, 33 tests): identity before the ridge start; equality with the closed-form linear map after it; gradient reaches the last layer of each sublayer; record independence; the MLP model is position-wise and the Transformer model is not; the two models differ only in attention parameters and are equal when the attention projection is zero; parameter and MAC counts equal the design note; both models built and run for the three pairs with bf16 input at each size's scale; padding records never enter the model; save and load with `weights_only=True`; old schemas rejected; incomplete payload config rejected; config validation; different channel and pointer sizes; the position encoding; a short training loop lowers the loss.

Also: `tests/test_collection_entrypoints.py` (collection train and evaluate entry points for both models), the analytic MAC count checked against torch's flop counter for three presets, and the training-CLI tests now go through the ridge path and check that `train` without `--ridge-init` fails.

Tests deleted: those of the removed structure (gate, patch embedding, positional-embedding options, old presets, pointer MLP, skip modes, old payload compatibility) and those of `mlp_context`.

Outside the test suite:

- GPU timing on gpu-server GPU 0 (forward only, about 10 seconds).
- Real-state smoke test on GPU 0: 60 MOSEv2 train cases, 300 updates, both models, three pairs, under two seconds per run. Held-out spatial error fell below the ridge start in all six runs (table in the design note, section 4). The mini-batch training loss is noisy at batch 8: it fell for two pairs and rose slightly for Base+ -> Large while the held-out error still fell. The held-out pointer error did not improve, which is expected under an MSE loss (D18). This is a check that the code trains, not a result.

## 6. What I could not check, and why

- **Tracking accuracy (J&F) of the new models.** No training run was allowed, and the evaluator is on the server with old model classes.
- **Whether attention helps in the new design.** Same reason. The earlier finding "not separable after fine-tuning" was for the old structures.
- **CUDA and multi-GPU training paths of `cmmt-state-training`.** The local machine has no CUDA; the 4 CUDA-gated tests are skipped. The two-process test runs on CPU (gloo) only.
- **Training the Large pairs with the official trainer.** The data loader on this branch accepts only Small -> Base+ (check 4).
- **Hyperparameters.** Learning rate, weight decay and schedule in `configs/state_training/*.json` are unchanged from the old models and were not tuned for the new ones.
- **The cause of the two-process test difference** beyond the explanation in D18.
- **Two venues were taken from memory, not from a primary page:** DETR (ECCV 2020) and ResNet (CVPR 2016). The technical claims of DETR and ResNet were checked in the text and the official code. The statement that SAM 2.1 adds a sine encoding to memory keys comes from the config file, not from the paper.
- **Whether the documents under `docs/architecture` and `docs/design` are fully consistent** with the new models. A helper agent reported that they do not describe the model structure; I did not read them in full (note in section 7).

## 7. Local commits

Nothing is pushed. No pull request was opened. The remote branch `origin/feat/translator-model-refactor` is still at `913e35b`.

| Hash | Message |
|---|---|
| `7d80e59` | refactor. remove the mlp_context translator |
| `d4ec72d` | refactor. rebuild both translators as a stitching layer plus a Transformer block |
| `5add87e` | docs. add the translator design note and the refactor decisions |
| `9f4feb3` | docs. describe the redesigned translators in the README and the training guide |
| (next commit) | docs. add the morning report and the progress log — the commit that contains this file |

`913e35b` (the literature report) was already on the branch and on the remote before this task.

Worktree: `/Users/rokpolar/Documents/종프2/vos-memory-translator-nonlinear-refactor` (branch `feat/translator-model-refactor`). Your main checkout stays on `feat/split-model-state-cache` with its uncommitted changes; I read two of its files and changed none. The untracked copy of `docs/translator_design_literature_grounding.md` is still in the main checkout and will block a switch to this branch there until you delete it.

On the server I wrote only under `/tmp` (two small folders, both removed) and read from `/workspace/states`. GPU 0 was used for about half a minute in total; GPU 1 was not used.

For the tests I created a throwaway virtual environment in the session scratchpad and installed `pytest` into it; torch is borrowed from the existing `sdk-env` conda environment, which was not modified.

Documentation outside the three new files: `README.md` and `docs/state_training.md` were rewritten for the new models by a helper agent and spot-checked by me; every command in them was checked against `--help`, none was executed. In `docs/architecture/cmmt-state-assembly-map.html` only the pointer label and its tooltip changed. `docs/design/*.md` and `docs/index.html` were left alone because they do not describe the model structure. I did not read those files in full myself.

One training-policy point I noticed and did not change: weight decay (1e-4) also applies to the stitching layer and the pointer map, so it pulls them towards zero and away from the ridge solution. It is small, but if you freeze or protect the ridge start, exclude these two layers from weight decay in `state_training/policy.py`.

