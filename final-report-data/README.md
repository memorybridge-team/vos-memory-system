# 최종 보고서 작성용 통합 실험 데이터북 (`final-report-data`)

이 폴더는 GPU 서버(`gpu-server`)와 본 저장소(`vos-memory-system`)에 축적된 **전체 연구 진행 과정, 실험 설계, 정확한 정량 수치, 신뢰구간, 비용 측정, 실패 원인 분석 및 시각화 자료**를 한곳에 집대성한 최종 보고서 작성용 마스터 레퍼런스다.

- 본 문서의 모든 핵심 수치는 각 실험 폴더의 원자료(JSON/CSV)에서 검증되었으며, 기계 판독용 통합 파일 [`master_metrics.json`](master_metrics.json)은 [`build_master_metrics.py`](build_master_metrics.py)로 언제든 재검증·재생성할 수 있다.

---

## 1. 전체 연구 진행 경과 (2026년 9월 ~ 12월)

| 단계 | 기간 | 폴더 | 핵심 질문 / 가설 | 핵심 결과 및 다음 단계 결정 |
|---|---|---|---|---|
| **Phase 1. 기초 검증 & 상태 동등성** | 2026-09 ~ 10 | [`test7`](../test7/README.md), [`test12`](../test12/README.md), [`cmmt-html`](../cmmt-html/README.md) | 동일 모델(Base+)의 메모리를 추출·재주입하면 과거 RGB 재처리(Full Replay) 없이 추적이 완전히 일치하는가? | LVOS 14편 361행 ΔJ&F = **0.000000**, CPU FP32 결정적 연산에서 출력 396/396·상태 36/36 완전 일치 확인. (이후 [`test20`](../test20/README.md)에서 Large PUMaVOS 34,593프레임 100.0% 일치 재확인) |
| **Phase 2. 초기 선형·비선형 전환 탐색** | 2026-10 | [`test2`](../test2/README.md), [`test10`](../test10/README.md), [`cmmt-evidence`](../cmmt-evidence/nonlinear-v2/README.md) | Small → Base+ 메모리 차이를 단순 아핀 변환(`Wx+b`, 69,952 params) 또는 초기 비선형 번역기(`r2`)로 연결할 수 있는가? | 직접 복사는 0~10점으로 붕괴하지만 단순 아핀/Ridge만으로도 60점대 복원. MSE 기반 비선형 모델(`r2`)은 대비 축소로 추적 상실 발생 |
| **Phase 3. 4모델 대규모 Canonical State 구축** | 2026-11-03 ~ 11-13 | [`test27-state-collection`](../test27-state-collection/README.md) | Tiny·Small·Base+·Large 4개 규모 간 모든 전환 쌍 학습을 위한 공통 상태 저장소 구축 | 5개 데이터셋(MOSEv2, LVOSv2, M3-VOS, VOST, PUMaVOS) × 4개 모델 = 각 **26,955 cases** (총 **107,820 canonical states**) 구축·검증 완료 |
| **Phase 4. 설계 검토·리팩토링·E2E FT** | 2026-11-04 ~ 11-16 | [`test14`](../test14/README.md), [`test26-design-check`](../test26-design-check/README.md), [`test22`](../test22/README.md), [`test21`](../test21/README.md) | (1) MSE 한계의 원인, (2) Ridge 초기화 + Pre-LN 1블록 구조 검증, (3) Residual vs Direct MLP, (4) 고정 타깃 통과 E2E 파인튜닝 효과 | MSE의 조건부 평균 수축이 핵심 병목. 3방향×3시드 검증(`test26`)에서 Large 타깃에 SR-Attention(`transformer`, 185,664 params)이 파라미터 동등 MLP보다 우월. E2E FT(`ftt`) 후 Small→Base+ PUMaVOS 50% **67.38**(vs Base+ 69.53), M3-VOS **61.37**(vs Base+ 60.23) 도달 |
| **Phase 5. 시간적 메모리 필요성 & 전환 비용** | 2026-11-13 ~ 11-23 | [`test25-tm-reset`](../test25-tm-reset/README.md), [`test15`](../test15/README.md) | (1) 시간적 메모리 리셋의 영향은? (2) 메모리 재개 vs 번역 vs 프롬프트 재시작(OLV/Restart)의 정확도와 비용 트레이드오프는? | 시간적 메모리 제거 시 LVOS −5.32·PUMaVOS −2.64 하락. 전환 지연은 선형/논문 번역기 **3.63–3.86 ms**로 OLV(**109.8 ms**) 대비 **28–30배** 빠르며 과거 RGB 불필요 |
| **Phase 6. 6방향(작은→큰) 확장 & 타 아키텍처(Cutie)** | 2026-11-26 ~ 12-01 | [`test20`](../test20/README.md), [`test16`](../test16/README.md) | (1) SAM 2.1 작은→큰 6방향 전체 확장 및 외부 설계(Gemini 3.31M) 비교, (2) Cutie-small→Cutie-base 일반화 | M3-VOS 6방향 모두 Transformer가 Ridge 대비 유의 상승(+0.71~+1.58) 및 5/6방향에서 Gemini 대비 우월. Cutie는 DAVIS 89.60·VOST 35.96 달성했으나 PUMaVOS 51.01(−11.65 vs Small)로 12월 1일 일시 중단 |
| **Phase 7. 실패 원인 정밀 규명 & 개선 시도** | 2026-12-01 ~ 12-08 | [`test18`](../test18/README.md), [`test19`](../test19/README.md), [`test20/reports`](../test20/reports/) | 왜 PUMaVOS에서 번역기가 Target 대비 −9.98점 떨어지는가? K/V 분리, 첫 프롬프트 재인코딩(`method1`), 읽기 정합 손실(`a2`)로 해결 가능한가? | PUMaVOS 격차의 **95.8%(+9.56점)**는 **첫 프롬프트 공간 메모리 오차** 때문(`method1` 74.55, 실패 22→1건, 추가 지연 +56.5 ms). K/V 분리 기각. 읽기 정합 학습(`a2`)만으로 추가 RGB 없이 PUMaVOS **+1.81**, M3-VOS **+1.44**(`method1` 이득의 **95.5%** 회복) |
| **Phase 8. 192D 영공간 이론·역방향 6방향·시각화** | 2026-12-11 ~ 12-16 | [`ieie-split`](../ieie-split/README.md), [`test21/theory-192d`](../test21/theory-192d/), [`test23`](../test23/README.md), [`test24-memory-viz`](../test24-memory-viz/README.md) | (1) `out_proj` 256D→64D 영공간(192D) 활용, (2) 표준 IEIE 분할 고정 및 큰→작은 6방향 전수 평가, (3) 메모리 내부 표현 시각화 | 256D `pix_256d_cond_me`가 S→L PUMaVOS **67.19**(+5.02 vs 64D rollout, 5.87 ms). 큰→작은 6방향(IEIE 분할)은 PUMaVOS에서 Target 대비 −5.4~−14.0점(Tiny 타깃 최대 격차), VOST는 오차범위 내 동등. PCA-RGB/객체축 시각화(`test24`)로 좌표계 불일치·점 격자 백본 고유성분·상속된 추적 오류(`dog_tail`)를 직접 확인 |

---

## 2. 데이터셋 분할 및 Canonical State 저장소

### 2.1 표준 데이터셋 분할 ([`ieie-split/`](../ieie-split/README.md), 전자공학회 논문 3.1절 기준)

파일 SHA-256: `d8ef11f05b075ae937567ffd04cc303d2becf90db126b113ae12976a7be610eb`

| 역할 | MOSEv2 (편) | LVOSv2 (편) | PUMaVOS (편) | VOST (편) | 비고 |
|---|---:|---:|---:|---:|---|
| **train** | 2,963 | 420 | — | — | 변환기 학습 및 정규화 통계 (`test23` 기준 20,541 cases: MOSEv2 18,738 + LVOSv2 1,803) |
| **validation** | 166 | 140 | — | — | 체크포인트·하이퍼파라미터 선택 (`test23` 기준 1,707 cases: MOSEv2 993 + LVOSv2 714) |
| **test** | 183 (내부 시험) | — | 24 (26객체) | 70 (114객체, 113채점) | 최종 보고 전용 |

### 2.2 GPU 서버 공유 Canonical State 현황 ([`test27-state-collection/`](../test27-state-collection/README.md))

4개 SAM 2.1 모델(**Tiny, Small, Base+, Large**) 각각 **26,955 cases** (총 **107,820 파일**) 보유:
- MOSEv2: train **20,841** / val **1,720**
- LVOSv2: train **1,803** / val **714**
- M3-VOS: val **1,589** (논문 분할 외 대규모 외부 평가셋; 50% 전환 471편/530객체 사용)
- VOST: val **210** (70편/114객체 × 전환 시점)
- PUMaVOS: val **78** (24편/26객체 × 25/50/75%)

> **보고서 작성 시 필수 주의 (분할 감사 결과, 2026-12-13 확인)**:
> - [`test20`](../test20/README.md)의 작은→큰 6방향 학습 인덱스(train 22,644 cases / val 714 cases)에는 MOSEv2 내부 시험 영상 1,110 cases와 검증 영상 993 cases가 train에 포함되어 있다. 평가는 외부 데이터셋(PUMaVOS, M3-VOS)으로 수행되어 테스트 누수는 없으나, [`test23`](../test23/README.md)(큰→작은 6방향, 표준 IEIE 분할, PUMaVOS·VOST 평가)과 학습 데이터 및 시험셋 구성이 다르므로 **동일 조건 1:1 직접 비교로 서술해서는 안 된다.**
> - [`test21/theory-192d/results_ieie_exact/`](../test21/theory-192d/results_ieie_exact/)와 [`test23/`](../test23/README.md)은 표준 IEIE 분할을 정확히 따른다.

---

## 3. 모델 아키텍처 및 연산량 비교

### 3.1 SAM 2.1 백본 및 메모리 규격
- 공통 메모리 텐서: `maskmem_features` `[K, 64, 64, 64]` (기본 `K=7`: conditioning 1 + non-conditioning 6, bfloat16), `obj_ptr` `[K, 256]` (float32).
- 상태 직렬화 크기: 단일 객체 canonical state 약 **8.02 ~ 8.40 MB** (`test15`, `test18`).
- 프레임당 추론 시간(RTX 4080 SUPER 기준): Small **39.4 ms**, Base+ **47.1 ms** (`test15`), Large **63.3 ms**(PUMaVOS) / **71.5 ms**(M3-VOS) (`test18`).

### 3.2 Translator 구조별 파라미터 수와 연산량 ([`test22/README.md`](../test22/README.md), [`test20`](../test20/README.md), [`test21`](../test21/README.md))

| 모델 | 공간 파라미터 | 포인터 파라미터 | 전체 파라미터 | 기록당 공간 MAC | 비고 |
|---|---:|---:|---:|---:|---|
| `linear` / `ridge` (64D) | 4,160 | 65,792 | **69,952** | 16.78M | 닫힌 형태 Ridge 해 기준선 |
| `fuser_256d_cond` (192D 영공간) | 20,608 | 65,792 | **86,400** | — | 첫 프롬프트 256D 선형 매핑 (`test21/theory-192d`) |
| `pix_256d_cond_me` (192D 영공간) | 69,952 | 65,792 | **135,744** | — | 첫 프롬프트 `pix_feat` 256D + Target Memory Encoder |
| `residual_mlp` | 37,376 | 65,792 | **103,168** | 150.99M | 선형 연결층 + Pre-LN FFN (ratio 4) |
| **`transformer` (표준 모델)** | **119,872** | **65,792** | **185,664** | **337.64M** | 선형 연결층(Ridge 초기화) + Pre-LN SR-Attn(sr=4, head=1) + FFN |
| `residual_mlp_matched` (대조군) | 119,936 | 65,792 | **185,728** | 486.54M | Attention 제거·파라미터 동등 대조군 (ratio 14) |
| `e2e_ctx` (`test14` 권장) | 210,880 | 65,792 | **276,672** | — | `mlp_context` + 선형 포인터 + 2라운드 E2E FT |
| `Gemini mscale_regime` (`test20`) | — | — | **3,312,902** | — | 외부 비교 설계 (표준 Transformer의 17.8배) |

---

## 4. 핵심 실험 정량 결과 총괄표

### 4.1 아키텍처 설계 검증 (3방향 × 3시드, [`test26-design-check/`](../test26-design-check/README.md))

MOSEv2 160 fit / 40 held-out, 2,000 updates, seed 0·1·2 평균 Held-out Spatial R² (`freeze_linear=False`):

| 방향 | Identity R² | Ridge R² | `residual_mlp` R² | `residual_mlp_matched` R² | **`transformer` R²** | `transformer` (선형층 고정) R² |
|---|---:|---:|---:|---:|---:|---:|
| Small → Base+ | −2.4363 | 0.7902 | 0.8058 | **0.8100** | 0.8082 | 0.8070 |
| Base+ → Large | −0.7072 | 0.7032 | 0.7404 | 0.7488 | **0.7570** | 0.7543 |
| Small → Large | −1.0396 | 0.6850 | 0.7143 | 0.7216 | **0.7244** | 0.7219 |

- **Residual vs Direct MLP 대규모 비교 (`test21/runs-summary/residual-vs-mlp-20261116/`)**: Small→Base+에서 Random-init Direct MLP vs Residual MLP는 PUMaVOS 25% **70.18 vs 70.02**(차이 −0.16 [−2.20, +1.62]), M3-VOS 530건 **63.07 vs 62.45**(차이 −0.62 [−1.20, −0.09], Ridge 60.98 대비 +2.09).

### 4.2 End-to-End 파인튜닝 효과 (Small → Base+, [`test14`](../test14/README.md) & [`test22`](../test22/README.md))

- **설계 검토 (`test14`, 영상 평균 J&F)**:
  - `legacy` (MSE): MOSE dev 60.79 / LVOS val 70.82 / M3-VOS(81편) 59.10 / PUMaVOS(25/50/75 평균) 68.38
  - **`e2e_ctx` (2라운드 E2E FT)**: MOSE dev **64.17** (+3.37) / LVOS val **73.74** (+2.93) / M3-VOS **62.00** (+2.90) / PUMaVOS **70.46** (+2.08)
  - Base+ 실제 상태: 64.58 / 75.84 / 60.80 / 74.23
- **리팩토링 표준 `transformer` (`test22/results/translator-refactor-20261112/`)**:
  - State validation loss: Ridge **0.5219** → Transformer **0.4908** (spatial MSE 0.1084 → 0.0893).
  - E2E FT (`ftt`, target pointer supervision, 12,000 updates):
    - PUMaVOS 25%: TF 66.45 → **`ftt` 70.83** (**+4.38** [+1.36, +7.82], Base+ 71.54 대비 −0.71)
    - PUMaVOS 50%: TF 64.32 → **`ftt` 67.38** (+3.05 [−0.21, +6.26], Base+ 69.53 대비 −2.15)
    - PUMaVOS 75%: TF 62.25 → **`ftt` 65.37** (**+3.12** [+1.42, +5.15], Base+ 67.54 대비 −2.18)
    - M3-VOS 50% (110 cases): TF 59.70 → **`ftt` 61.37** (**+1.67** [+0.05, +3.31], Base+ 60.23 대비 +1.14)

### 4.3 12방향 전체 평가 — (A) 작은 → 큰 6방향 ([`test20/`](../test20/README.md))

> 학습: `six-direction-training` 인덱스(323,857 train records / 11,424 val records), 평가: PUMaVOS(24편/26객체) 50% 전환 및 M3-VOS(471편/530객체) 50% 전환. (PUMaVOS 25%·75% 전체 표는 [`test20/README.md`](../test20/README.md) 참조)

| 방향 | 데이터셋 (50%) | Src | Tgt | Direct | Ridge | **TF (186K)** | Gemini (3.31M) | OLV | TF − Ridge [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Tiny → Small | PUMaVOS | 74.24 | 72.93 | 0.00 | 61.46 | **68.18** | 64.27 | 71.34 | +6.72 [+2.31, +12.00] |
| Tiny → Base+ | PUMaVOS | 74.24 | 69.50 | 1.47 | 61.92 | **63.39** | 61.19 | 70.13 | +1.47 [−1.98, +4.47] |
| Tiny → Large | PUMaVOS | 74.24 | 74.28 | 6.83 | 63.91 | **62.05** | 63.51 | 73.17 | −1.86 [−6.88, +1.52] |
| Small → Base+ | PUMaVOS | 72.93 | 69.50 | 0.01 | 64.03 | **64.33** | 62.41 | 72.00 | +0.29 [−0.25, +0.98] |
| Small → Large | PUMaVOS | 72.93 | 74.28 | 0.17 | 61.94 | **66.47** | 66.49 | 74.24 | +4.53 [+0.01, +11.54] |
| Base+ → Large | PUMaVOS | 69.50 | 74.28 | 0.00 | 63.57 | **65.85** | 63.86 | 71.33 | +2.28 [−0.40, +5.46] |
| Tiny → Small | M3-VOS (530) | 63.64 | 62.71 | 0.00 | 60.77 | **61.57** | 60.18 | 66.79 | +0.80 [+0.20, +1.44] |
| Tiny → Base+ | M3-VOS (530) | 63.64 | 60.91 | 6.62 | 59.95 | **61.53** | 59.50 | 65.83 | +1.58 [+0.81, +2.37] |
| Tiny → Large | M3-VOS (530) | 63.64 | 64.54 | 8.87 | 60.78 | **62.12** | 59.57 | 66.73 | +1.34 [+0.50, +2.20] |
| Small → Base+ | M3-VOS (530) | 62.71 | 60.91 | 0.72 | 59.80 | **61.01** | 59.60 | 65.13 | +1.21 [+0.40, +2.06] |
| Small → Large | M3-VOS (530) | 62.71 | 64.54 | 2.74 | 60.93 | **61.96** | 61.88 | 66.27 | +1.03 [+0.37, +1.77] |
| Base+ → Large | M3-VOS (530) | 60.91 | 64.54 | 1.26 | 60.20 | **60.91** | 59.95 | 64.14 | +0.71 [+0.08, +1.36] |

- **Tiny → Large GT-Dice FT (`test20/results/tiny_large_gt_dice/`)**: M3-VOS 50% **62.09 → 63.55** (**+1.46** [+0.68, +2.25]), PUMaVOS 75% **62.40 → 65.32** (**+2.92** [+0.01, +7.31]).

### 4.4 12방향 전체 평가 — (B) 큰 → 작은 6방향 ([`test23/`](../test23/README.md), 표준 IEIE 분할)

> 학습: `ieie-split` train 20,541 cases / val 1,707 cases, 평가: PUMaVOS(24편/26객체) 50% 전환 및 VOST val(70편/113채점 객체) 50% 전환. (PUMaVOS 25%·75% 전체 표는 [`test23/README.md`](../test23/README.md) 참조)

| 방향 | 데이터셋 (50%) | Src | Tgt | Ridge | **TF** | Restart (마지막 마스크) | TF − Tgt [95% CI] | TF − Ridge [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|---|
| Large → Small | PUMaVOS | 74.28 | 72.93 | 62.94 | **66.11** | 72.62 | −6.82 [−14.60, +1.30] | +3.17 [+0.32, +7.81] |
| Large → Base+ | PUMaVOS | 74.28 | 69.50 | 60.15 | **64.08** | 71.23 | −5.42 [−10.47, −1.65] | +3.93 [+1.25, +7.38] |
| Base+ → Small | PUMaVOS | 69.50 | 72.93 | 63.00 | **64.93** | 72.20 | −8.00 [−16.23, −1.12] | +1.92 [+0.31, +3.97] |
| Large → Tiny | PUMaVOS | 74.28 | 74.24 | 55.67 | **61.51** | 71.42 | −12.74 [−19.85, −5.73] | +5.84 [+0.35, +12.89] |
| Base+ → Tiny | PUMaVOS | 69.50 | 74.24 | 57.86 | **60.22** | 72.62 | −14.02 [−21.14, −6.91] | +2.36 [−1.01, +6.41] |
| Small → Tiny | PUMaVOS | 72.93 | 74.24 | 63.74 | **65.71** | 73.71 | −8.53 [−14.07, −3.63] | +1.97 [+0.17, +4.37] |
| Large → Small | VOST (113) | 40.43 | 40.97 | 39.80 | **39.77** | 41.93 | −1.20 [−4.24, +1.60] | −0.02 [−1.37, +1.16] |
| Large → Base+ | VOST (113) | 40.43 | 38.20 | 39.21 | **38.93** | 43.48 | +0.73 [−3.04, +4.51] | −0.28 [−1.59, +0.89] |
| Base+ → Small | VOST (113) | 38.20 | 40.97 | 38.67 | **39.66** | 42.41 | −1.31 [−5.60, +3.09] | +0.99 [−0.56, +2.66] |
| Large → Tiny | VOST (113) | 40.43 | 41.47 | 39.32 | **41.19** | 42.41 | −0.28 [−3.49, +3.23] | +1.87 [−0.77, +4.75] |
| Base+ → Tiny | VOST (113) | 38.20 | 41.47 | 38.36 | **37.44** | 43.67 | −4.03 [−7.75, −0.68] | −0.92 [−2.14, +0.25] |
| Small → Tiny | VOST (113) | 40.97 | 41.47 | 40.89 | **41.59** | 44.16 | +0.12 [−3.48, +3.51] | +0.69 [−1.11, +2.63] |

### 4.5 실패 원인 규명 및 개선 실험 (Small → Large, [`test18`](../test18/README.md) & [`test19`](../test19/README.md))

PUMaVOS 78건(25/50/75%) · M3-VOS 530건(50%):

| 방법 | 분류 | PUMaVOS J&F (실패≥10) | M3-VOS J&F (실패≥10) | 핵심 의미 |
|---|---|---:|---:|---|
| `target` (Large 단독) | 상한 | 74.98 (0) | 64.54 (0) | 기준 상한 |
| `OLV` (초기+최근 마스크 재인코딩) | 과거 RGB 필요 | 73.50 (8) | 66.27 (62) | 2장 재인코딩 (109.8~204.7 ms) |
| **`method 1` (`native_prompt_spatial`)** | 첫 프롬프트 1장만 재인코딩 | **74.55 (1)** | **63.35 (47)** | **PUMaVOS 격차의 95.8% 해소** (+9.56 vs TT), 추가 56.5–65.5 ms |
| `restart` (첫 프롬프트만 재시작) | 번역 메모리 미사용 | 73.47 (3) | **57.16 (90)** | M3-VOS에서 `method1` 대비 **−6.18점** → 번역된 최근 메모리의 실질 가치 입증 |
| `feature_prompt` | 특징 기반 보정 | 69.07 (11) | 62.50 (67) | TT 대비 PUMaVOS +4.08 |
| **`a2` (`test19` 읽기 정합 손실)** | **순수 번역기 학습 (RGB 0장)** | **66.80 (18)** | **63.29 (59)** | **추가 RGB 없이 PUMaVOS +1.81, M3-VOS +1.44 (`method1` 이득의 95.5% 회복)** |
| `a1` (`test19` 첫 프롬프트 50% 가중) | 순수 번역기 학습 | 65.10 (22) | 62.18 (76) | 단순 가중치 효과 미미 (+0.11 / +0.34) |
| `TT` / `c0` (기존 MSE Transformer) | 순수 번역기 기준 | 64.99 (22) | 61.96 (81) | 전환 지연 **11.17 ms** (Large 0.16–0.18프레임) |
| `TR` / `RT` / `RR` (`test18` K/V 분리) | K/V 분리 가설 검증 | 64.54 / 63.33 / 61.17 | 61.80 / 61.52 / 61.14 | K/V 분리 가설 기각 (전 조건 TT 이하) |

- **Attention Share 진단 (`test19`)**: 첫 프롬프트(`cond`) attention 비중이 Target **0.2851** → TT **0.2386**으로 감소하나, `a2`가 **0.2570**으로 부분 복원, `method1`이 **0.2836**으로 완전 복원.

### 4.6 192D 영공간 이론 및 선형 변환 ([`test21/theory-192d/`](../test21/theory-192d/03_192D_실험결과_보고서.md), 표준 IEIE 분할)

`out_proj` 256D→64D 병목에서 버려지는 192D 영공간 정보를 복구(50% 전환):

| 방법 | S→B+ PUMaVOS (26) | S→B+ VOST (113) | S→L PUMaVOS (26) | S→L VOST (113) | S→L 전환 시간 | S→L 추가 GPU 메모리 |
|---|---:|---:|---:|---:|---:|---:|
| `target_native` | 69.50 | 38.25 | 74.28 | 40.45 | — | — |
| `direct` | 0.01 | 0.00 | 0.17 | 1.08 | 1.10 ms | 3.0 MiB |
| `mem_64d_rollout` (기존 64D) | 64.00 | 41.09 | 62.17 | 39.58 | 3.56 ms | 48.0 MiB |
| `mem_64d_tf` (Teacher-Forced) | 64.28 | 41.50 | 64.44 | 41.81 | 3.56 ms | 48.0 MiB |
| `null_192d` | 65.27 | 40.78 | 65.53 | 40.51 | 9.13 ms | 192.0 MiB |
| `fuser_256d_all` | 65.65 | 41.19 | 66.78 | **41.85** | 8.94 ms | 160.0 MiB |
| `fuser_256d_cond` | **65.88** | 40.89 | 66.58 | 41.77 | 4.00 ms | 52.2 MiB |
| `pix_256d_cond_me` | 61.19 | **42.43** | **67.19** | 41.00 | 5.87 ms | 70.5 MiB |
| `olv` / `full_replay` (비용 참고) | — | — | — | — | 204.71 / 23,183.32 ms | 787.2 / 792.6 MiB |

### 4.7 시간적 메모리 리셋([`test25`](../test25-tm-reset/README.md)) & 메모리 재개 비용([`test15`](../test15/README.md))

- **시간적 메모리 리셋 (`test25`, 69편/84객체 `post` 구간)**: 전체 −1.18 ± 1.63 (LVOS **−5.32**, PUMaVOS **−2.64**, M3-VOS **+2.67**, VOST **+3.55**).
- **Small → Base+ 전환 정확도·비용 통합 (`test15`, PUMaVOS 78 + M3-VOS 110 정확도 / 608 전환 비용)**:
  - OLV: 합산 J&F **68.00** (PUMaVOS 71.45, M3 64.55) | **109.8 ms** (2.33프레임) | +552 MB
  - 선형 변환(`conv_strip_vm`): 합산 J&F **66.14** (70.06, 62.22) | **3.63 ms** (0.08프레임, **OLV 대비 30.2배 빠름**) | +82 MB
  - Base+ 자체 재개(`resume`): 합산 J&F **64.91** (69.53, 60.28) | **1.74 ms** (0.04프레임) | +3 MB
  - 논문 번역기 `r2`: 합산 J&F **61.88** (64.66, 59.09) | **3.86 ms** (0.08프레임, **OLV 대비 28.2배 빠름**) | +85 MB
  - 처음 프롬프트만(`restart_p0`): 합산 J&F **57.98** (65.72, 50.24) | **34.9 ms** | +310 MB

### 4.8 타 아키텍처 일반화: Cutie-small → Cutie-base ([`test16/`](../test16/README.md), 2026-12-01 일시 중단)

- **DAVIS 2017 val (30편, t=5 전환)**: Small 89.51 | Base 90.30 | 직접 복사 45.67 (22.89 ms) | **Translator v1 89.60 (23.13 ms)** | OLV 90.54 (33.96 ms) | Full Replay 90.30 (103.48 ms).
- **DAVIS v1 외부 평가 (P6, 25/50/75% 120조건, 과거 RGB 0회)**: LVOSv2 Small 54.23 / 직접복사 14.32 / **Translator 50.36** / Base 59.24; M3-VOS Small 60.99 / 직접복사 7.91 / **Translator 62.50** / Base 66.54.
- **IEIE 논문 분할 보류·외부 평가 (FIFO + sensory 1×1 변환기)**:
  - MOSEv2 중복 미검출(126편): **62.32** (+2.68 vs sensory 0, −1.61 vs Small) | 지연 24.11 ms
  - PUMaVOS(24편): **51.01** (+4.91 vs sensory 0, **−11.65 vs Small**) | 지연 26.41 ms
  - VOST val(70편): **35.96** (+2.97 vs sensory 0, **+1.69 vs Small**) | 지연 21.05 ms

### 4.9 내부 메모리 시각화 주요 발견 ([`test24-memory-viz/`](../test24-memory-viz/README.md))

PUMaVOS 대표 2사례(`billie_hair` 정상 0.916→0.914, `dog_tail` 붕괴 0.847→0.0)의 Small→Large 변환 단계별 시각화(14장 PNG):
1. 직접 복사 실패는 정보 부재가 아니라 **좌표계 회전/불일치**(객체축 분리도 `d′` 0.45 / −0.67 → 선형 stitch만으로 `d′ ≈ 4` 회복).
2. 잔차 오차의 규칙적 점 격자는 **Large 백본 고유의 register/artifact 패턴**으로 Small 입력만으로 재구성 불가.
3. `dog_tail` 붕괴는 번역 오차가 아니라 **Small의 오추적 상태(의자 다리)가 그대로 상속된 결과**(Small 단독도 전환 후 J&F 0.0).
4. PCA 상위 1–3축(분산 27–32%) 복원 R²는 0.82–0.83이나, 중위 11–30축에서 0.61–0.65로 하락하며 전체 오차의 43–51%가 집중됨.

---

## 5. 최종 보고서용 그림(Figure) 및 원자료 색인

| 보고서 활용 주제 | 그림 / 핵심 원자료 경로 |
|---|---|
| 시스템·상태 조립 아키텍처 | [`cmmt-html/architecture/cmmt-state-assembly-map.html`](../cmmt-html/architecture/cmmt-state-assembly-map.html) |
| 메모리 변환 단계별 시각화 (PCA-RGB, 오차 지도, 객체축, Attention, 잔차) | [`test24-memory-viz/figures/`](../test24-memory-viz/figures/) (14장 PNG) |
| Small→Base+ 설계 검토 및 논문 비교 그림 | [`test14/results/figures/`](../test14/results/figures/) (`jf_vs_base.png`, `pumavos_by_switch.png`, `pumavos_vs_paper.png`) |
| 시간적 메모리 리셋 곡선 및 구간별 막대 그래프 | [`test25-tm-reset/results_final/jf_curve_by_dataset.png`](../test25-tm-reset/results_final/jf_curve_by_dataset.png), [`jf_windows_bar.png`](../test25-tm-reset/results_final/jf_windows_bar.png) |
| 12방향 J&F 원자료 (작은→큰 6 + 큰→작은 6) | [`test20/results/six_direction_jf_full/summary-full.json`](../test20/results/six_direction_jf_full/summary-full.json), [`test23/results/summary/`](../test23/results/summary/) |
| 실패 원인(K/V 분리·`method1`·`a2`·Attention 비중) 원자료 | [`test18/results/`](../test18/results/), [`test19/results/`](../test19/results/), [`test20/reports/`](../test20/reports/) |
| 192D 영공간 이론·결과·비용 원자료 | [`test21/theory-192d/`](../test21/theory-192d/) |
| 전환 지연·메모리 비용 원자료 | [`test15/results/cost_v2_summary.json`](../test15/results/cost_v2_summary.json), [`test18/results/switch_cost/summary.json`](../test18/results/switch_cost/summary.json), [`test21/theory-192d/results_ieie_exact/cost_S2L.json`](../test21/theory-192d/results_ieie_exact/cost_S2L.json) |
| 기계 판독용 전체 통합 지표 JSON | [`final-report-data/master_metrics.json`](master_metrics.json) |
