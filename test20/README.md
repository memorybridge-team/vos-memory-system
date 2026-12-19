# test20 — 6방향 학습 비교와 6방향 평가 분석

Tiny, Small, Base+, Large 가운데 **작은 모델 → 큰 모델** 6방향에서 전환 후 J&F를 비교한 실험이다.

- `run_train.sh`, `jf_queue*.sh`: Gemini 설계(`sandbox_copy`, 변경 없음)를 방향별로 학습하고 평가하는 큐
- `jf/`: Gemini, 선형(TF), OLV, Target, Source 비교 (`final_compare.json`, `compare.py`, `gemini_eval.py`)
- `reports/`: Transformer Translator의 6방향 평가와 2026-12-01~02 후속 분석
  - `6방향_평가_절.md`: 6방향 J&F 표(PUMaVOS 50% 전환, M³-VOS 50% 전환)
  - `small-tracking-conditioned-20261201.md`, `translator-failures-20261202.md`, `small-to-large-state-ablation-20261202.md`, `pumavos-vs-m3vos-20261202.md`, `memory-transfer-design-20261202.md`
  - 분석 스크립트: `*.py`, `claude-analysis-scripts/`

## 범위와 한계
- 방향은 작은 → 큰 6개뿐이다. 역방향(큰 → 작은) 6방향은 [`../test23/`](../test23/README.md)에 있다.
- 2026-12-19 아카이브 보강: 서버 `~/cmmt-six-direction-training/`, `~/vos-memory-system/test20/runs/train/`, `~/sandbox-build/`의 모든 핵심 학습·평가 요약 원자료(6방향 학습 이력, `summary-full.json`, Tiny→Large GT-Dice 파인튜닝, PUMaVOS Large 자체 재주입 검증, Prompt Error Probe Gate, Gemini 6방향 학습 이력, Sandbox J&F 요약)를 [`results/`](results/)에 첨부했다. (대용량 체크포인트·케이스별 원본 텐서만 제외)
- **분할 주의**: `six-direction-training` 학습 인덱스(22,644 train cases, 323,857 train records / 714 val cases, 11,424 val records)에는 MOSEv2 시험 영상 1,110 case와 검증 영상 993 case가 train에 포함되어 있다(2026-12-13 점검). 또한 평가는 PUMaVOS(24편/26객체)와 M3-VOS(471편/530객체)이며 VOST는 포함되지 않았다. 표준 IEIE 분할 기준 역방향 6방향은 `test23/`을 참고한다.

## 1. Transformer Translator 6방향 학습 결과 (`results/six_direction_training/`)

출처 커밋 `0d05c9c6` (`test22` 구조, `TransformerStateTranslator`, Ridge 초기화, AdamW, 2-GPU DDP, train 323,857 records / val 11,424 records).

| 방향 | 마지막 epoch | 선택 epoch | train loss | val loss | val spatial (norm) | val pointer (norm) | val cond loss | val non-cond loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tiny → Small | 26 | 25 | 0.3983 | 0.4377 | 0.0959 | 0.3418 | 0.5599 | 0.4296 |
| Tiny → Base+ | 25 | 17 | 0.4870 | 0.5073 | 0.1524 | 0.3549 | 0.3608 | 0.5171 |
| Tiny → Large | 26 | 25 | 0.6280 | 0.7376 | 0.2008 | 0.5368 | 0.6208 | 0.7454 |
| Small → Base+ | 35 | 27 | 0.4579 | 0.4908 | 0.1381 | 0.3527 | 0.2488 | 0.5070 |
| Small → Large | 28 | 20 | 0.5718 | 0.6862 | 0.1898 | 0.4964 | 0.2350 | 0.7163 |
| Base+ → Large | 38 | 34 | 0.5634 | 0.6698 | 0.1651 | 0.5047 | 0.4190 | 0.6865 |

## 2. 6방향 전환 후 J&F 평가 (`results/six_direction_jf_full/summary-full.json`, `jf/final_compare.json`)

### PUMaVOS (24편, 26객체) — 25% / 50% / 75% 전환

| 방향 | 전환 | Src | Tgt | Direct | Ridge | **TF** | Gemini | OLV | TF − Ridge [95% CI] | Gemini − TF [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Tiny → Small | 25% | 75.46 | 76.29 | 0.00 | 59.19 | **70.01** | 61.39 | 74.14 | +10.82 [+3.98, +19.89] | −8.62 [−16.96, −2.38] |
| Tiny → Small | 50% | 74.24 | 72.93 | 0.00 | 61.46 | **68.18** | 64.27 | 71.34 | +6.72 [+2.31, +12.00] | −3.91 [−7.18, −1.08] |
| Tiny → Small | 75% | 74.22 | 69.15 | 0.00 | 62.48 | **68.45** | 64.43 | 70.66 | +5.97 [+0.89, +12.54] | −4.02 [−9.52, +0.06] |
| Tiny → Base+ | 25% | 75.46 | 71.52 | 2.90 | 62.85 | **62.30** | 61.97 | 72.69 | −0.55 [−7.86, +5.00] | −0.33 [−5.88, +7.06] |
| Tiny → Base+ | 50% | 74.24 | 69.50 | 1.47 | 61.92 | **63.39** | 61.19 | 70.13 | +1.47 [−1.98, +4.47] | −2.20 [−4.79, −0.26] |
| Tiny → Base+ | 75% | 74.22 | 67.56 | 1.54 | 63.67 | **63.76** | 62.01 | 67.45 | +0.09 [−2.05, +2.89] | −1.75 [−5.59, +0.51] |
| Tiny → Large | 25% | 75.46 | 76.95 | 6.15 | 62.00 | **65.32** | 61.90 | 76.31 | +3.33 [−2.46, +9.94] | −3.42 [−9.04, +0.08] |
| Tiny → Large | 50% | 74.24 | 74.28 | 6.83 | 63.91 | **62.05** | 63.51 | 73.17 | −1.86 [−6.88, +1.52] | +1.46 [−1.68, +6.79] |
| Tiny → Large | 75% | 74.22 | 73.69 | 9.65 | 62.03 | **62.40** | 61.79 | 72.52 | +0.37 [−1.44, +2.07] | −0.61 [−1.54, +0.03] |
| Small → Base+ | 25% | 76.29 | 71.52 | 0.00 | 65.59 | **66.42** | 61.81 | 75.04 | +0.83 [−0.99, +3.72] | −4.61 [−10.95, −0.74] |
| Small → Base+ | 50% | 72.93 | 69.50 | 0.01 | 64.03 | **64.33** | 62.41 | 72.00 | +0.29 [−0.25, +0.98] | −1.92 [−3.98, −0.46] |
| Small → Base+ | 75% | 69.15 | 67.56 | 0.01 | 61.23 | **62.28** | 59.61 | 67.32 | +1.05 [+0.30, +2.27] | −2.68 [−6.26, −0.38] |
| Small → Large | 25% | 76.29 | 76.95 | 0.00 | 61.75 | **67.54** | 68.79 | 76.77 | +5.79 [+0.38, +13.56] | +1.25 [−0.32, +3.13] |
| Small → Large | 50% | 72.93 | 74.28 | 0.17 | 61.94 | **66.47** | 66.49 | 74.24 | +4.53 [+0.01, +11.54] | +0.02 [−1.87, +1.85] |
| Small → Large | 75% | 69.15 | 73.69 | 0.00 | 60.03 | **60.97** | 60.68 | 69.50 | +0.94 [−1.67, +3.47] | −0.29 [−2.82, +2.44] |
| Base+ → Large | 25% | 71.52 | 76.95 | 0.00 | 62.33 | **67.54** | 63.36 | 74.89 | +5.20 [+0.65, +12.15] | −4.18 [−11.16, +0.48] |
| Base+ → Large | 50% | 69.50 | 74.28 | 0.00 | 63.57 | **65.85** | 63.86 | 71.33 | +2.28 [−0.40, +5.46] | −1.99 [−4.50, +0.04] |
| Base+ → Large | 75% | 67.56 | 73.69 | 0.01 | 61.78 | **63.98** | 61.42 | 71.14 | +2.20 [−1.02, +7.02] | −2.56 [−7.71, +0.27] |

### M3-VOS 전체 (471편, 530객체) — 50% 전환

| 방향 | Src | Tgt | Direct | Ridge | **TF** | Gemini | OLV | TF − Ridge [95% CI] | Gemini − TF [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| Tiny → Small | 63.64 | 62.71 | 0.00 | 60.77 | **61.57** | 60.18 | 66.79 | +0.80 [+0.20, +1.44] | −1.39 [−2.14, −0.66] |
| Tiny → Base+ | 63.64 | 60.91 | 6.62 | 59.95 | **61.53** | 59.50 | 65.83 | +1.58 [+0.81, +2.37] | −2.02 [−2.90, −1.24] |
| Tiny → Large | 63.64 | 64.54 | 8.87 | 60.78 | **62.12** | 59.57 | 66.73 | +1.34 [+0.50, +2.20] | −2.54 [−3.50, −1.62] |
| Small → Base+ | 62.71 | 60.91 | 0.72 | 59.80 | **61.01** | 59.60 | 65.13 | +1.21 [+0.40, +2.06] | −1.41 [−2.23, −0.63] |
| Small → Large | 62.71 | 64.54 | 2.74 | 60.93 | **61.96** | 61.88 | 66.27 | +1.03 [+0.37, +1.77] | −0.09 [−0.72, +0.57] |
| Base+ → Large | 60.91 | 64.54 | 1.26 | 60.20 | **60.91** | 59.95 | 64.14 | +0.71 [+0.08, +1.36] | −0.96 [−1.73, −0.21] |

- **핵심 요약**:
  - Direct 복사는 전 방향에서 0~9.7점으로 완전 붕괴한다.
  - Transformer(`TF`)는 M3-VOS 6방향 모두에서 Ridge보다 통계적으로 유의하게 높다(+0.71 ~ +1.58점).
  - Gemini 설계(`mscale_regime`, 3.31M params)는 Small→Large(PUMaVOS +0.02, M3-VOS −0.09)를 제외한 나머지 5방향에서 Transformer(186K params)보다 유의하게 낮았다(M3-VOS −0.96 ~ −2.54점).

## 3. 추가 후속 실험 (`results/`)

### A. Tiny → Large GT-Dice 파인튜닝 (`results/tiny_large_gt_dice/comparison.json`)

고정된 Large 메모리 리더를 통과시켜 GT 마스크 Dice 손실로 3 epoch 추가 학습(lr=1e-5, seed 17, selected epoch 1):

| 데이터셋 | 전환 | n | `state_only` (기존 TF) | `state_dice` (GT-Dice FT) | OLV | Δ (`state_dice − state_only`) [95% CI] | OLV 격차 (전 → 후) |
|---|---:|---:|---:|---:|---:|---|---:|
| PUMaVOS | 25% | 26 | 65.47 | 63.04 | 76.31 | −2.43 [−7.41, +1.13] | 10.84 → 13.27 |
| PUMaVOS | 50% | 26 | 64.43 | 64.62 | 73.17 | +0.20 [−2.65, +2.74] | 8.74 → 8.55 |
| PUMaVOS | 75% | 26 | 62.40 | **65.32** | 72.52 | **+2.92 [+0.01, +7.31]** | 10.12 → 7.20 |
| M3-VOS | 50% | 530 | 62.09 | **63.55** | 66.73 | **+1.46 [+0.68, +2.25]** | 4.64 → 3.18 |

### B. PUMaVOS Large 자체 상태 재주입 무결성 검증 (`results/puma_large_self/summary.json`)

Large가 스스로 만든 상태를 canonical 상태 추출 → 재주입했을 때 원본 실행과 100% 동일한지 검증:
- 25% 전환: native **76.95** vs reinject **76.95** (17,294 / 17,294 프레임 **100.0% 일치**)
- 50% 전환: native **74.28** vs reinject **74.28** (11,530 / 11,530 프레임 **100.0% 일치**)
- 75% 전환: native **73.69** vs reinject **73.69** (5,769 / 5,769 프레임 **100.0% 일치**)

### C. Prompt Error Probe + Gate 진단 (`results/prompt_error_probe_gate/`)

대표 실패·정상 6개 케이스에서 첫 프롬프트 오차 성분 분해:
- `vlog` obj2: translator 8.39 → native_prompt 66.58 / repair_object_cells 30.87 / repair_background_cells 34.31 / **shift_error 70.26**
- `half_face_1` obj1: translator 58.94 → native_prompt 80.58 / repair_object_cells 66.31 / repair_background_cells 39.49 / **shift_error 76.05**
- `0152_solidify_water_4` obj1: translator 15.43 → native_prompt 98.54 / **shift_error 96.92**
- `0255_heat_corns_2` obj1: translator 61.19 → native_prompt 99.03 / **repair_object_cells 98.99**

### D. Sandbox 초기 J&F 검증 (`results/sandbox_build/`)
- `jf-small-large` (LVOS 3 + MOSE 1 = 4 cases): model J&F 89.50 vs oracle 95.58 (gap −6.08)
- `jf-tiny-large` (LVOS 9 + MOSE 69 = 78 cases): model J&F 55.23 vs oracle 66.84 (gap −11.60 [−19.27, −3.83])
