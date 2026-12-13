# Small·Base+·Large closed-form 선형 메모리 전달

작성: 2026-11-08 (gpu-server 실행, 작업 폴더 `/workspace/linear-transfer-large-20261108`)

## 요약

- Small 상태를 Large에 그대로 넣으면 J&F가 0이다. Small→Large를 closed-form 선형 map으로 풀면 공간 메모리 R²가 외부 집합에서 0.70~0.73이다(Base+ target은 0.79~0.81). 반복 학습 없이 약 20분이 걸린다.
- 이 map(conv: 3×3 + 공간 평균)으로 Large에 주입하면 J&F가 PUMaVOS 65.92, M3-VOS 63.59다. Large 단독보다 각각 9.06, 2.88 낮고, M3-VOS에서는 Small 단독과 같다. 손실은 소수 case에 몰린다(case별 중앙값 −0.66, −0.09).
- 손실은 거의 전부 conditioning record(prompt 프레임 기억)의 공간 메모리에서 온다. 이 record는 bank에 끝까지 남는다. 포인터와 recent record는 거의 영향이 없다.
- 이 record의 closed-form R²는 약 0.75에서 포화한다. 오차의 구조를 그대로 두고 크기만 줄이면 R² 0.98에서도 손실이 남는다. 그러나 같은 크기의 오차를 위치만 옮기거나 잡음으로 바꾸면 손실은 −1.35~−1.96에 그친다. 추적을 무너뜨리는 것은 오차의 크기가 아니라 장면과 정렬된 구조다.
- Base+ target에서 conv는 MSE로 학습한 paper translator와 같다(PUMaVOS +0.18, M3-VOS +1.10). Conv보다 확실히 나은 것은 e2e fine-tuning 모델(+1~2)과 Base+ 자신의 conditioning record를 더하는 pin5(+4~5)다.
- 출력 대비를 fit 통계로 키우는 보정(채널별 상수 64개)은 상태 MSE를 5~12% 늘리지만 J&F를 올린다. Conv 기준 Large M3-VOS +1.96, Base+ PUMaVOS +4.13, Base+ M3-VOS +2.06이고, Large PUMaVOS에서는 +0.26이다. Large M3-VOS에서 보정한 conv는 Large 단독과 구별되지 않는다(−0.92 [−3.56, +1.78]). Base+ M3-VOS에서는 paper(+3.16)와 e2e fine-tuning 모델(+0.87)보다 높고, 두 CI 모두 0을 넘는다. Base+ PUMaVOS에서도 평균은 높지만 CI가 0을 포함하고, 이득의 대부분이 영상 하나(vlog)에서 온다.
- 결론: 선형 map은 Small→Large 주입을 처음으로 가능하게 하고, Base+에서는 MSE 학습 translator와 같은 정확도를 학습 없이 낸다. 대비 보정을 더하면 e2e fine-tuning 모델과 같거나 높다. 남은 격차는 conditioning record의 장면 정렬 오차에서 온다. 상태 MSE는 이 오차를 따로 겨냥하지 않는다. MSE를 늘리는 보정이 J&F를 올린 것도 같은 점을 보여 준다. 개선하려면 학습 목표를 바꿔야 한다.

## 1. 목적과 범위

기존 closed-form 실험(`closed-form-full-20261026`, `linear-spatial-20261027`)은 Small→Base+ state-pair만 사용했다. 이번에는 팀이 공유한 state catalog의 Small·Base+·Large 상태로 같은 회귀 규약을 확장했다. 질문은 두 가지다.

1. Small 상태로 Large 상태를 affine으로 얼마나 복원하는가? 학습된 Small→Base+ translator는 Large에 주입하면 J&F 0이었다.
2. 복원한 상태를 실제 SAM2에 주입하면 후속 분할이 얼마나 유지되는가? Large와 Base+ 각각을 target으로 평가하고, Base+에서는 기존 학습 translator와 같은 case로 비교한다.

SAM2 가중치는 고정한다. 계수는 충분통계로 직접 푼다. Optimizer와 epoch 반복은 없다.

## 2. 데이터와 규약

입력은 `/workspace/states/indexes/catalog.json`(sha256 `d53b735f…`)의 26,955 case 전체다. 각 case에는 같은 영상·객체·첫 프레임 prompt·전환 프레임에서 세 모델이 독립 rollout으로 만든 active memory가 있다. 세 모델의 `frame_indices`, `validity`, `is_conditioning`, switch가 모두 같았고, 모든 파일의 sha256이 sidecar와 일치했다.

| split | 용도 | cases | videos | records (cond / recent) |
|---|---|---:|---:|---:|
| fit (LVOSv2·MOSEv2 train) | 계수 적합 | 22,644 | 3,715 | 22,644 / 301,213 |
| LVOSv2 validation | alpha 선택(development) | 714 | 140 | 714 / 10,710 |
| MOSEv2 validation | 지표만 | 1,720 | 432 | 1,720 / 25,038 |
| M3-VOS | 외부 지표 | 1,589 | 471 | 1,589 / 23,821 |
| PUMaVOS | 외부 지표 | 78 | 24 | 78 / 1,170 |
| VOST | 외부 지표 | 210 | 70 | 210 / 3,130 |

Fit과 다른 split의 video ID는 겹치지 않는다. 다만 이전 점검에서 MOSE validation과 LVOS validation 일부는 fit과 같은 장면이었다. M3-VOS·PUMaVOS·VOST가 장면 기준의 외부 집합이다.

| 항목 | 설정 |
|---|---|
| Pair | S→B, S→L, B→L. 공간과 포인터는 독립 map |
| 공간 후보 | affine(64), affine_mean(128), conv3(576), conv3_mean(640). B→L은 affine·affine_mean만 |
| 포인터 후보 | affine(256), pointer_mean(256 + 공간 평균 64) |
| Grouping | shared: 모든 record에 한 map. split: conditioning record와 recent record에 각각 map |
| 관측 | 유효 record 전체, 64×64 위치 전체. 3×3은 0 padding, 열 순서 (dy, dx, channel) |
| 풀이 | FP64 raw sum → 중심화 → `linear_transfer.regression.solve`. lambda = alpha·trace(G)/d, alpha 0은 최소노름 OLS |
| 선택 | Alpha 0, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 1 중 development MSE 최소, 상대 동률 1e-8이면 작은 alpha. Split은 group별 선택 |
| Export | FP32. 주입 시 공간 BF16, 포인터 FP32 |

선택된 alpha는 모두 0~1e-6이었다. 관측 수가 많아 정규화는 사실상 작동하지 않는다. 이전 LVOS·MOSE 단독 적합과 같은 결론이다.

## 3. 상태 복원

R²는 각 split 자체 평균을 기준으로 한 분산 가중 R²다. 전체 표와 alpha는 [state_tables.md](state_tables.md), 원값은 [results.json](results.json)에 있다.

### 공간 메모리 (shared)

| pair | map | LVOS val (dev) | MOSE val | M3-VOS | PUMaVOS | VOST |
|---|---|---:|---:|---:|---:|---:|
| S→B | direct | -2.420 | -2.620 | -2.315 | -2.600 | -2.246 |
| S→B | affine | 0.778 | 0.763 | 0.754 | 0.761 | 0.786 |
| S→B | conv3 | 0.805 | 0.789 | 0.784 | 0.792 | 0.810 |
| S→B | conv3_mean | **0.809** | **0.793** | **0.789** | **0.796** | **0.813** |
| S→L | direct | -1.054 | -1.098 | -1.006 | -1.088 | -0.979 |
| S→L | affine | 0.675 | 0.669 | 0.645 | 0.662 | 0.687 |
| S→L | conv3 | 0.725 | 0.714 | 0.694 | 0.714 | 0.731 |
| S→L | conv3_mean | **0.728** | **0.718** | **0.698** | **0.718** | **0.733** |
| B→L | affine | 0.696 | 0.686 | 0.669 | 0.691 | 0.702 |
| B→L | affine_mean | 0.703 | 0.695 | 0.678 | 0.697 | 0.708 |

- 3×3 이웃이 R²를 S→B에서 약 0.03, S→L에서 약 0.05 올린다. 공간 평균 추가는 0.004~0.007이다.
- Large는 Base+보다 약 0.08~0.09 낮다. 같은 1×1 map에서 B→L(dev 0.696)은 S→L(0.675)보다 0.02 높을 뿐이다. Source보다 Large target 자체가 어렵다.
- Split은 공간에서 효과가 없다(pooled R² 차이 0.0002 이하). Conditioning record와 recent record의 R²도 비슷하다(S→L conv3_mean dev 0.736 / 0.727).
- Large 공간 메모리의 fit RMS²는 2.048, Base+는 0.649다. 같은 R²에서도 Large의 절대 MSE가 크다.
- 외부 집합의 R²는 development와 0.01~0.03 차이다. 장면이 겹치지 않는 집합에서도 유지된다.

### 객체 포인터

| pair | map | grouping | LVOS val (dev) | MOSE val | M3-VOS | PUMaVOS | VOST |
|---|---|---|---:|---:|---:|---:|---:|
| S→B | affine | shared | 0.349 | 0.353 | 0.220 | 0.211 | 0.302 |
| S→B | pointer_mean | shared | 0.357 | 0.356 | 0.231 | 0.225 | 0.312 |
| S→B | pointer_mean | split | 0.362 | 0.357 | 0.238 | 0.222 | 0.315 |
| S→L | affine | shared | 0.310 | 0.332 | 0.171 | 0.390 | 0.271 |
| S→L | pointer_mean | shared | 0.325 | 0.338 | 0.200 | 0.391 | 0.281 |
| S→L | pointer_mean | split | 0.328 | 0.340 | 0.199 | 0.391 | 0.283 |

포인터 R²는 0.2~0.4로 낮다. 외부 집합 값은 이전 design review의 800 case 분석(M3-VOS+PUMaVOS 약 0.20)과 비슷하다. 공간보다 훨씬 어렵지만, Large가 Base+보다 특별히 어렵지는 않다.

Conditioning record의 포인터는 shared map에서 거의 예측되지 않는다(S→L pointer_mean dev R² 0.344, M3-VOS 0.031, PUMaVOS -0.662). Split map은 development에서 0.599로 오르지만 외부 집합에서는 일정하지 않다(M3-VOS 0.149, PUMaVOS -0.387, VOST 0.311). S→L affine split은 M3-VOS conditioning 포인터에서 -5.3까지 떨어졌다. Conditioning 포인터는 case마다 하나라 표본이 적고, 분포 밖에서 쉽게 틀린다.

### Base+의 no-object 포인터

Base+는 GT mask로 prompt한 conditioning frame에서도 포인터를 자주 학습된 no-object 상수(`no_obj_ptr`)로 바꾼다. Mask decoder가 그 frame의 object score를 0 이하로 낸 경우다. Small·Large에서는 드물다.

| split | Small | Base+ | Large |
|---|---:|---:|---:|
| fit | 272 (1.2%) | 6,313 (27.9%) | 12 (0.05%) |
| LVOS val | 0 | 267 (37.4%) | 0 |
| M3-VOS | 0 | 699 (44.0%) | 0 |
| PUMaVOS | 0 | 21 (26.9%) | 0 |

괄호는 conditioning record 대비 비율이다. Recent record의 no-object 비율은 세 모델이 비슷하다(fit 약 23%). Base+ conditioning 포인터의 이 이산적 전환은 Small 상태에서 선형으로 예측할 수 없다. S→B conditioning 포인터 R²가 낮은 한 원인이다.

## 4. 실제 SAM2 주입: Large target

평가기는 design review의 live 평가기(`unseen_eval` + `unseen_more`)를 그대로 쓴다.

- 객체 시작은 GT가 처음 보이는 프레임이다. 전환 프레임은 시작 + 비율·(끝 − 시작)이다.
- Prompt는 첫 프레임 GT mask 하나뿐이다.
- 점수는 전환 이후 GT가 보이는 프레임의 J&F 평균(×100)을 case별로 평균한 값이다.
- Large target은 Base+ predictor를 `sam2.1_hiera_large`로 바꿔 만든다(`experiments/large_vos_eval.py`).
- Small을 전환 프레임까지 돌리고 active memory를 변환해 Large에 넣는다. 이후는 Large가 끝까지 추적한다.
- CI는 영상 단위 paired bootstrap(5,000회, seed 7)이다.

| 방법 | 공간 메모리 | 포인터 | 파라미터 |
|---|---|---|---:|
| direct | Small 상태 그대로 | 그대로 | 0 |
| affine | 1×1 affine | affine | 69,952 |
| conv | 3×3 conv + 공간 평균(conv3_mean) | pointer_mean | 123,200 |
| affine_split, conv_split | conditioning·recent record에 각각 map | 각각 | 2배 |
| OLV (baseline) | Large에 원래 prompt frame의 GT mask와 Small의 마지막 가시 프레임 mask를 다시 넣는다. 그 두 프레임의 RGB만 허용 | | 0 |
| target_ref (점검) | Large 자신의 상태를 같은 경로로 주입 | | — |

Map은 fit split으로 적합했고 alpha는 LVOS validation으로 골랐다(`vos/mappers_fp32.pt`). Target_ref가 Large 단독 실행과 모든 case에서 같으므로 주입 경로는 정확하다.

### PUMaVOS: 78 case (26 객체 × 전환 25/50/75%, 24 영상)

| 방법 | 25% | 50% | 75% | 평균 | Δ vs Large [95% CI] | 중앙값 Δ | ±2 이내 | −20 미만 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Large | 76.95 | 74.28 | 73.69 | **74.98** | | | | |
| target_ref | 76.95 | 74.28 | 73.69 | 74.98 | 0.00 | 0.00 | 100% | 0% |
| Small | 76.29 | 72.93 | 69.15 | 72.79 | −2.18 [−8.04, +2.46] | −0.16 | 60% | 6% |
| OLV | 76.77 | 74.24 | 69.50 | 73.50 | −1.47 [−4.71, +2.04] | 0.00 | 63% | 5% |
| direct | 0.00 | 0.17 | 0.00 | 0.06 | −74.92 | −88.57 | 5% | 94% |
| affine | 61.62 | 61.96 | 60.01 | 61.20 | −13.78 [−20.91, −6.35] | −0.98 | 53% | 24% |
| affine_split | 64.64 | 64.67 | 60.80 | 63.37 | −11.61 [−18.71, −4.99] | −0.76 | 51% | 19% |
| conv | 67.99 | 66.12 | 63.65 | **65.92** | −9.06 [−16.15, −2.90] | −0.66 | 54% | 15% |
| conv_split | 68.57 | 66.51 | 61.92 | 65.67 | −9.31 [−16.38, −2.99] | −0.67 | 56% | 18% |

### M3-VOS: 110 case (81 영상, 전환 50%)

| 방법 | J&F | Δ vs Large [95% CI] | Δ vs Small [95% CI] | 중앙값 Δ | ±2 이내 | −20 미만 |
|---|---:|---:|---:|---:|---:|---:|
| Large | **66.47** | | +3.25 [+0.16, +6.42] | | | |
| Small | 63.22 | −3.25 [−6.47, −0.11] | | −0.09 | 47% | 13% |
| OLV | 65.49 | −0.98 [−4.14, +2.10] | +2.27 [−0.30, +4.89] | 0.00 | 50% | 8% |
| direct | 0.70 | −65.78 | −62.53 | −73.05 | 5% | 90% |
| affine | 63.20 | −3.27 [−5.85, −0.75] | −0.02 [−3.03, +3.10] | −0.16 | 51% | 9% |
| affine_split | 63.12 | −3.35 [−5.83, −0.96] | −0.10 [−3.00, +2.94] | −0.13 | 55% | 10% |
| conv | **63.59** | −2.88 [−5.35, −0.52] | +0.37 [−2.29, +3.15] | −0.09 | 55% | 9% |
| conv_split | 64.03 | −2.44 [−4.86, +0.25] | +0.81 [−1.91, +3.75] | −0.03 | 54% | 7% |

중앙값 Δ, ±2 이내, −20 미만은 case별 (방법 − Large)의 분포다. 방법끼리의 비교(affine, split) CI는 같은 case를 담은 `vos/summary_large_*_gain`의 값이다.

- 선형 map 하나로 J&F가 0(direct)에서 PUMaVOS 61–66, M3-VOS 63–64로 올라간다. 학습된 Small→Base+ translator는 Large에 넣으면 0이었다.
- M3-VOS에서 conv는 Small과 같은 수준이다(+0.37 [−2.29, +3.15]). PUMaVOS에서는 Small보다 6.9 낮다(−6.87 [−13.78, +0.14]).
- 손실은 소수 case에 몰린다. Conv의 case별 중앙값은 −0.66(PUMaVOS), −0.09(M3-VOS)이고 절반 이상이 ±2 이내다. 평균을 끌어내리는 것은 −20 미만으로 무너진 case다(PUMaVOS 15%, M3-VOS 9%).
- 3×3 이웃은 PUMaVOS에서 affine보다 +4.72 [+1.00, +9.06] 높다. M3-VOS에서는 +0.39 [−1.15, +2.00]다.
- Split은 J&F에서도 이득이 없다. Conv_split − conv는 PUMaVOS −0.25 [−1.90, +0.89], M3-VOS +0.44 [−0.85, +1.59]이다.
- OLV는 Large와 거의 같다. 다만 OLV는 과거 프레임 2개를 Large로 다시 인코딩하는 baseline이다.

## 5. 손실의 위치: conditioning record의 공간 메모리

### 부분 교체 진단

PUMaVOS에서 conv가 가장 크게 잃은 7개 영상(vlog, half_face_1, half_face_2, eye_area, nails, dog_tail, guitar)을 골랐다. 9 객체 × 전환 3개 = 27 case다. 변환 상태의 일부만 남기고 나머지는 Large 자신의 상태로 바꿨다(`experiments/run_vos_diag.sh`). Large 상태를 쓰므로 방법이 아니라 진단이다.

| 방법 | 변환 상태를 쓴 부분 | Large 상태를 쓴 부분 | J&F | Δ vs Large [95% CI] | Δ vs conv [95% CI] |
|---|---|---|---:|---:|---:|
| Large | — | 전부 | 63.22 | | +24.81 [+15.18, +31.73] |
| Small | — | — | 56.32 | −6.90 [−23.89, +7.02] | +17.92 [−0.65, +29.73] |
| conv | 전부 | — | 38.41 | −24.81 [−31.88, −15.18] | |
| sp_only | 공간 메모리 전부 | 포인터 전부 | 39.05 | −24.17 [−30.78, −15.02] | +0.64 [−0.02, +1.13] |
| cond_only | conditioning record(공간·포인터) | recent record | 40.75 | −22.47 [−31.60, −10.30] | +2.34 [−1.33, +11.70] |
| recent_only | recent record(공간·포인터) | conditioning record | 61.90 | −1.33 [−10.58, +4.04] | +23.49 [+11.06, +32.56] |
| ptr_only | 포인터 전부 | 공간 메모리 전부 | 63.40 | +0.18 [+0.01, +0.58] | +24.99 [+15.30, +32.30] |

- 손실은 거의 전부 conditioning record의 공간 메모리에서 온다. 그 record만 변환하면 conv만큼 잃고, 그 record만 Large 것으로 두면 Large 수준이 된다.
- 변환 포인터는 R²가 0.2–0.4인데도 J&F를 바꾸지 않는다(ptr_only +0.18).
- 27 case 중 예외는 dog_tail 75% 하나다. Small이 이미 객체를 잃은 case(Small 0)로, 이때는 recent record가 실패를 옮긴다(recent_only 0, cond_only 84.6).
- 이유는 bank 교체 규칙이다. 전환 후 Large는 프레임마다 자기 메모리를 쓴다. 변환한 recent 공간 record는 6 프레임, 포인터는 16 프레임 안에 빠진다. Conditioning record는 끝까지 남고 모든 프레임이 참조한다.

### 상태 오차는 무너지는 case를 가리키지 않는다

Conditioning record의 오차가 큰 case가 무너지는지 확인했다(`experiments/cond_record_analysis.py`). Catalog의 같은 case에 평가기와 같은 연산(FP32 conv, BF16 전달)으로 conv map을 적용해 Large record와 비교했다. 일치한 case는 PUMaVOS 78/78, M3-VOS 107/110이다. 객체 신호는 prompt mask 영역 평균 feature에서 나머지 영역 평균을 뺀 64차원 벡터다.

| Conditioning record 지표 | PUMaVOS 무너짐 (5) | PUMaVOS 유지 (52) | M3-VOS 무너짐 (4) | M3-VOS 유지 (73) | Spearman ρ, PUMaVOS / M3-VOS |
|---|---:|---:|---:|---:|---:|
| record 내 R² | 0.721 | 0.715 | 0.679 | 0.720 | −0.11 / +0.09 |
| contrast (변환/Large 표준편차) | 0.856 | 0.862 | 0.870 | 0.870 | 0.00 / −0.04 |
| 객체 신호 크기 비 | 0.930 | 0.919 | 0.937 | 0.924 | −0.01 / +0.11 |
| 객체 신호 cosine | 0.952 | 0.963 | 0.963 | 0.964 | +0.25 / −0.09 |

무너짐은 conv − Large < −20이면서 Small − Large > −10인 case다. 유지는 |conv − Large| ≤ 5인 case다. ρ는 각 지표와 conv − Large의 순위상관이다. 모든 ρ의 영상 단위 95% CI가 0을 포함한다.

무너진 case의 오차는 유지된 case와 같은 크기다. 모든 case가 R² 약 0.72로 복원되고, 같은 크기의 오차가 어떤 case는 무너뜨리고 어떤 case는 그대로 둔다. 따라서 오차가 큰 case를 골라 고치는 방식은 통하지 않는다. 오차를 전반적으로 줄여야 한다.

### Closed-form으로 conditioning record를 더 복원할 수 있는가

Conditioning record만 대상으로 입력을 늘린 map을 같은 규약(FP64 raw sum, development MSE로 alpha 선택)으로 풀었다(`experiments/cond_map_capacity.py`). Fit은 hash 순서로 고른 fit case 6,000개의 conditioning record다(2,460만 위치). 평가는 각 split의 conditioning record 전체다. 계산은 21분이다.

| map (S→L, conditioning record) | 입력 | LVOS val (dev) | PUMaVOS | M3-VOS | VOST |
|---|---:|---:|---:|---:|---:|
| affine_mean | 128 | 0.690 | 0.675 | 0.672 | 0.703 |
| conv3_mean (J&F에 쓴 구조) | 640 | 0.737 | 0.726 | 0.718 | 0.746 |
| conv5_mean | 1,664 | 0.746 | 0.737 | 0.729 | 0.753 |
| conv3_mean + Small conditioning 포인터 | 896 | 0.737 | 0.726 | 0.717 | 0.746 |
| conv5_mean + Small conditioning 포인터 | 1,920 | 0.746 | 0.737 | 0.728 | 0.753 |

- 이웃을 1×1에서 3×3으로 넓히면 R²가 0.047 오르지만, 3×3에서 5×5로는 0.009~0.011만 오른다.
- Small의 포인터를 전역 입력으로 더해도 R²는 그대로다.
- Conditioning record의 closed-form R²는 약 0.75에서 포화한다. 선형 map을 넓혀서는 이 record의 오차를 크게 줄일 수 없다.

### 오차를 줄이면 얼마나 회복되는가

같은 27 case에서 conditioning record의 공간 메모리만 Large 상태 + w·(conv 변환 − Large 상태)로 바꿨다(`experiments/run_vos_mix.sh`, 평가기 v3). Recent record와 포인터는 conv 그대로다. w=0은 recent_only, w=1은 conv와 같다. 오차가 w배가 되므로 이 record의 R²는 약 1 − w²(1 − 0.72)다. Large 상태를 쓰는 진단이다.

| w | 예상 R² | J&F | Δ vs w=0 [95% CI] | conv에서 무너진 12 case 중 −20 미만 | 그 12 case에서 남은 손실 비율 |
|---:|---:|---:|---:|---:|---:|
| 0 (recent_only) | 1.00 | 61.90 | | 0 | 0 |
| 0.25 | 0.98 | 56.71 | −5.19 [−8.84, −1.05] | 1 | 0.26 |
| 0.5 | 0.93 | 46.03 | −15.86 [−24.46, −5.12] | 8 | 0.72 |
| 0.75 | 0.84 | 41.43 | −20.46 [−30.69, −7.93] | 10 | 0.91 |
| 1 (conv) | 0.72 | 38.41 | −23.49 [−32.58, −11.15] | 12 | 1 |

무너진 case는 conv − recent_only < −20인 case다. 남은 손실 비율은 그 case들의 (w − recent_only) 합을 (conv − recent_only) 합으로 나눈 값이다.

- 오차를 절반으로 줄여도(MSE 1/4, R² 약 0.93) 평균 손실의 2/3가 남는다. 1/4로 줄여도(R² 약 0.98) −5.19다.
- Case마다 문턱이 있다. 문턱 아래에서는 거의 유지되고, 넘으면 빠르게 conv 수준으로 떨어진다. 무너진 12 case 대부분의 문턱은 w 0.25~0.5 사이다.
- 오차의 구조를 그대로 두고 크기만 줄이면 이 record에 R² 0.98 이상이 필요하다. Closed-form 한계(0.75) 근처에서 R²를 조금 올리는 것으로는 Large 격차가 닫히지 않는다. 다음 절에서 보듯 이 조건은 오차가 장면과 정렬되어 있기 때문에 생긴다.
- 이 27 case는 conv가 크게 잃은 영상에서 골랐다. PUMaVOS 전체를 대표하지 않는다. 전체 78 case에서는 conv가 R² 약 0.72로도 절반 이상을 ±2 안에서 유지한다.

### 오차의 크기인가 구조인가

같은 27 case에서 conditioning record의 conv 오차 e = (conv 변환 − Large 상태)를 형태만 바꿔 넣었다(`experiments/run_vos_shape.sh`, 평가기 v4). Recent record와 포인터는 conv 그대로다. Large 상태를 쓰는 진단이다.

| 방법 | 넣은 오차 | 에너지 (conv = 1) | J&F | Δ vs recent_only [95% CI] | 중앙값 Δ | −20 미만 | 무너진 12 case 평균 Δ |
|---|---|---:|---:|---:|---:|---:|---:|
| recent_only | 없음 | 0 | 61.90 | | | | |
| roll | e를 가로·세로로 32칸 순환 이동. 통계는 같고 장면과 어긋남 | 1 | 60.55 | −1.35 [−4.97, +0.89] | −0.87 | 0% | −1.92 |
| noise | 채널별 평균제곱이 같은 가우시안(seed 0) | 1 | 59.94 | −1.96 [−3.11, −0.90] | −1.97 | 0% | −3.51 |
| bias | e의 채널별 공간 평균만 | 일부 | 60.00 | −1.89 [−3.37, −0.74] | −0.34 | 0% | −3.39 |
| mix25 | 0.25·e, 제자리 | 1/16 | 56.71 | −5.19 [−8.84, −1.05] | −3.99 | 4% | −10.11 |
| conv | e 그대로 | 1 | 38.41 | −23.49 [−32.56, −11.06] | −18.99 | 44% | −38.31 |

무너진 12 case는 conv − recent_only < −20인 case다(앞 절과 같다).

- 같은 크기의 오차라도 장면과 어긋나면 거의 해가 없다. Roll은 conv와 에너지, 채널 공분산, 공간 상관이 모두 같지만 −1.35이고, −20 미만으로 무너진 case가 없다.
- 제자리에 남긴 오차 1/4(에너지 1/16)이 위치를 옮긴 오차 전체보다 해롭다. 무너진 12 case에서 mix25는 −10.11, roll은 −1.92다.
- 이 record의 오차는 크기가 아니라 장면과 정렬된 구조 때문에 추적을 무너뜨린다. 에너지 기준인 상태 R²는 이 손실을 재지 못한다. 무너진 case와 유지된 case의 R²가 같았던 것(앞 절)과도 맞는다.
- Design review도 Base+에서 같은 현상을 보았다. Legacy translator의 conditioning 공간 오차와 같은 크기의 무구조 잡음(`cond_noise`)은 MOSE dev에서 −0.27~−1.13이었다.
- 예외는 eye_area 75%다. Large 단독도 42.9로 무너지는 case이고, roll −16.0, bias −16.9로 어떤 오차에도 민감하다.

해석: 번역기는 전체 MSE보다 장면과 정렬된 오차를 줄여야 한다. 객체와 주변의 구분을 흐리는 오차가 후보다. Base+에서 SAM2를 거쳐 fine-tuning한 e2e 모델이 MSE 모델보다 나은 것(6절)도 이 방향과 맞는다. 다만 정렬된 오차 중 어느 성분이 결정적인지는 이번에 분해하지 않았다.

## 6. 실제 SAM2 주입: Base+ target

Base+ target에서는 design review의 translator와 같은 case로 비교한다. 이번 실행에 paper translator를 함께 넣었다. Legacy·ridge·e2e 열은 design review 실행(`runs/unseen/pumavos*`, `m3vos*`)을 영상·객체·전환 프레임으로 붙였다. 두 실행의 Small·Base+ 단독 값은 PUMaVOS에서 최대 1.15 다르다(78 case 중 10 case). M3-VOS에서는 110 case 중 31 case가 다르고, 1 이상 다른 것은 3 case다. 그중 두 case(0008_use_measure_3 Small −63.3, 0012_break_brocolli_3 Small −9.4)는 Small 단독 추적이 전환 이후에만 갈라졌다. 변환 방법은 두 실행에서 같은 수준이었다(0008에서 약 97). 전환 시점의 상태가 같았으므로 방법 비교에는 영향이 없다.

| 방법 | 설명 | 파라미터 |
|---|---|---:|
| paper | 논문 Translator(r2 epoch 26). 상태 MSE로 학습한 transformer | 457,216 |
| legacy | Design review의 별도 MSE 학습(epoch 27). 같은 구조 | 457,216 |
| ridge | Design review의 1×1 ridge. 이번 affine과 같은 구조 | 69,952 |
| e2e_ctx_f, e2e3_ctx_f | MSE 모델을 고정된 Base+ memory attention과 mask decoder를 거쳐 fine-tuning(2차, 3차) | |
| e2e3_ctx_pin5 | e2e3_ctx_f + 전환 5 프레임 뒤 Base+ 자신의 record를 conditioning 칸에 추가 | |

### PUMaVOS: 78 case (26 객체 × 전환 25/50/75%, 24 영상)

| 방법 | 25% | 50% | 75% | 평균 | Δ vs paper [95% CI] | Δ vs conv [95% CI] | 중앙값 Δ | ±2 이내 | −20 미만 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base+ | 71.52 | 69.50 | 67.56 | **69.53** | +4.86 [+1.94, +8.44] | +4.68 [+1.80, +8.30] | | | |
| Small | 76.29 | 72.93 | 69.15 | 72.79 | +8.13 [+1.07, +14.82] | +7.94 [+0.91, +14.77] | +0.21 | 59% | 4% |
| OLV | 74.99 | 72.00 | 67.32 | 71.44 | +6.78 [+2.49, +11.46] | +6.59 [+2.32, +11.14] | +0.10 | 69% | 3% |
| direct | 0.00 | 0.01 | 0.01 | 0.01 | −64.66 | −64.84 | −88.08 | 9% | 87% |
| paper | 66.71 | 65.08 | 62.21 | 64.66 | | −0.18 [−1.15, +0.60] | −0.50 | 62% | 4% |
| legacy | 66.01 | 64.62 | 62.04 | 64.22 | −0.44 [−1.16, +0.06] | −0.63 [−1.60, +0.08] | −0.50 | 59% | 5% |
| ridge | 65.12 | 64.03 | 61.25 | 63.46 | −1.20 [−2.22, −0.39] | −1.38 [−2.46, −0.46] | −0.59 | 58% | 6% |
| e2e_ctx_f | 69.36 | 64.42 | 65.31 | 66.36 | +1.70 [−0.13, +3.65] | +1.51 [−0.24, +3.34] | −0.07 | 64% | 5% |
| e2e3_ctx_f | 69.51 | 65.99 | 65.06 | 66.86 | +2.19 [+0.29, +4.11] | +2.01 [+0.21, +3.73] | −0.10 | 64% | 4% |
| e2e3_ctx_pin5 | 72.69 | 69.55 | 64.83 | 69.02 | +4.36 [+1.11, +7.68] | +4.18 [+1.05, +7.36] | −0.03 | 67% | 3% |
| affine | 65.08 | 64.04 | 61.25 | 63.46 | −1.21 [−2.23, −0.44] | −1.39 [−2.44, −0.46] | −0.59 | 56% | 6% |
| affine_split | 65.38 | 62.63 | 61.76 | 63.26 | −1.41 [−3.01, −0.27] | −1.59 [−3.31, −0.35] | −0.58 | 59% | 6% |
| conv | 66.74 | 64.99 | 62.81 | **64.85** | +0.18 [−0.59, +1.18] | | −0.49 | 60% | 4% |
| conv_split | 68.20 | 65.27 | 63.45 | 65.64 | +0.98 [−0.22, +2.46] | +0.80 [+0.11, +1.53] | −0.34 | 63% | 4% |

### M3-VOS: 110 case (81 영상, 전환 50%)

| 방법 | J&F | Δ vs paper [95% CI] | Δ vs conv [95% CI] | 중앙값 Δ | ±2 이내 | −20 미만 |
|---|---:|---:|---:|---:|---:|---:|
| Base+ | **60.28** | +1.19 [−1.33, +3.68] | +0.09 [−2.21, +2.51] | | | |
| Small | 63.22 | +4.14 [+1.22, +7.12] | +3.04 [+0.25, +6.14] | +0.10 | 46% | 7% |
| OLV | 64.56 | +5.47 [+2.82, +8.32] | +4.37 [+1.91, +6.96] | +0.17 | 55% | 5% |
| paper | 59.09 | | −1.10 [−2.39, +0.00] | +0.00 | 61% | 9% |
| legacy | 58.73 | −0.36 [−1.73, +0.72] | −1.46 [−2.61, −0.50] | −0.01 | 60% | 9% |
| ridge | 58.55 | −0.53 [−1.85, +0.69] | −1.64 [−3.09, −0.33] | −0.03 | 55% | 8% |
| e2e_ctx_f | 61.53 | +2.45 [+0.35, +4.53] | +1.35 [−0.24, +2.98] | +0.03 | 69% | 4% |
| e2e3_ctx_f | 61.38 | +2.29 [+0.22, +4.40] | +1.19 [−0.27, +2.76] | +0.03 | 70% | 5% |
| e2e3_ctx_pin5 | 65.57 | +6.48 [+3.77, +9.38] | +5.38 [+2.94, +8.05] | +0.37 | 53% | 4% |
| affine | 58.70 | −0.38 [−1.67, +0.82] | −1.48 [−2.98, −0.13] | −0.01 | 56% | 8% |
| affine_split | 58.34 | −0.74 [−2.09, +0.46] | −1.84 [−3.31, −0.62] | −0.01 | 55% | 9% |
| conv | **60.19** | +1.10 [−0.04, +2.41] | | −0.00 | 64% | 6% |
| conv_split | 59.83 | +0.75 [−0.53, +2.06] | −0.35 [−1.10, +0.24] | −0.01 | 65% | 6% |

중앙값 Δ, ±2 이내, −20 미만은 case별 (방법 − Base+)의 분포다.

- Conv는 paper와 같거나 약간 높다(PUMaVOS +0.18 [−0.59, +1.18], M3-VOS +1.10 [−0.04, +2.41]). 학습 없이 푼 123,200 파라미터 map이 MSE로 학습한 457,216 파라미터 translator와 같은 J&F를 낸다. M3-VOS에서는 Base+ 단독과도 같다(−0.09).
- Affine, ridge, legacy, paper는 서로 가깝다(PUMaVOS 63.46~64.66, M3-VOS 58.55~59.09). Affine은 design review의 ridge와 같은 1×1 구조이고, fit을 22,644 case로 늘려도 J&F는 바뀌지 않는다.
- 3×3 이웃은 두 집합 모두 affine보다 낫다(PUMaVOS +1.39 [+0.46, +2.44], M3-VOS +1.48 [+0.13, +2.98]). Large에서의 이득(PUMaVOS +4.72)보다 작다.
- Split은 일정하지 않다(conv_split − conv: PUMaVOS +0.80 [+0.11, +1.53], M3-VOS −0.35 [−1.10, +0.24]).
- E2e fine-tuning은 conv보다 1~2 높다(e2e3_ctx_f: PUMaVOS +2.01 [+0.21, +3.73], M3-VOS +1.19 [−0.27, +2.76]). Pin5는 4~5 높지만 Base+ 자신의 conditioning record를 더하므로 순수한 translator 비교가 아니다. 5절에서 conditioning record가 병목이었던 것과 맞는 결과다.
- 7절의 대비 보정을 더하면 conv가 e2e3_ctx_f와 같거나 높아진다.

## 7. 출력 대비 보정

MSE 회귀는 조건부 평균을 내므로 출력의 대비가 target보다 작다. Large conditioning record에서 변환/Large 표준편차 비는 약 0.86이었다(5절). 각 record의 채널 평균 주변 편차를 fit 데이터에서 구한 분산 비로 키우는 보정(vm, 채널별, `experiments/variance_gain.py`)을 J&F로 확인했다.

보정은 ŷ' = m + g_c·(ŷ − m)이다. m은 각 record의 채널별 공간 평균이고, g_c는 fit case 1,000개(영상당 하나)에서 구한 채널별 √(target 편차 제곱합 / 예측 편차 제곱합)이다. m이 source의 선형 함수이므로 보정한 map도 affine이다. 공간 메모리의 모든 record에 적용하고 포인터는 그대로 둔다. Split map에는 shared map의 g_c를 쓴다. J&F를 보고 정한 값은 없다. 실행은 `experiments/run_vos_gain_jobs.sh`(평가기 v2)이고, 보정하지 않은 방법의 값은 4·6절 실행에서 같은 case로 붙였다.

| map | g_c 중앙값 [범위] | 예측/target 분산 비 (fit) | 상태 MSE 증가 (dev / M3-VOS / PUMaVOS) |
|---|---:|---:|---:|
| S→L conv | 1.18 [1.10, 1.30] | 0.72 | +8.5% / +9.8% / +10.0% |
| S→L affine | 1.23 [1.12, 1.36] | 0.67 | +10.3% / +11.4% / +11.7% |
| S→B conv | 1.12 [1.07, 1.17] | 0.81 | +5.0% / +7.0% / +8.8% |
| S→B affine | 1.14 [1.09, 1.25] | 0.77 | +5.7% / +7.1% / +9.1% |

MSE는 영상당 한 case씩 뽑은 표본(dev 140, M3-VOS 300, PUMaVOS 24 case)에서 쟀다. 보정은 상태 MSE를 5~12% 늘린다. 3절의 R²로 환산하면 0.01~0.04 낮아진다. 상태 기준으로는 나빠지는 변경이다.

### J&F

| 방법 | Large PUMaVOS | Large M3-VOS | Base+ PUMaVOS | Base+ M3-VOS |
|---|---:|---:|---:|---:|
| target 단독 | 74.98 | 66.47 | 69.53 | 60.28 |
| Small 단독 | 72.79 | 63.22 | 72.79 | 63.22 |
| paper | | | 64.66 | 59.09 |
| e2e3_ctx_f | | | 66.86 | 61.38 |
| affine → affine_vm | 61.20 → 64.26 | 63.20 → 65.28 | 63.46 → 65.66 | 58.70 → 62.13 |
| conv → conv_vm | 65.92 → 66.18 | 63.59 → 65.55 | 64.85 → **68.98** | 60.19 → **62.25** |
| conv_split → conv_split_vm | 65.67 → 65.90 | 64.03 → 65.77 | 65.64 → 68.82 | 59.83 → 61.78 |

| 비교: 평균 Δ [95% CI] | Large PUMaVOS | Large M3-VOS | Base+ PUMaVOS | Base+ M3-VOS |
|---|---:|---:|---:|---:|
| affine_vm − affine | +3.06 [−1.59, +8.27] | +2.07 [−0.33, +4.36] | +2.21 [−0.66, +4.81] | +3.42 [+1.32, +5.89] |
| conv_vm − conv | +0.26 [−3.66, +3.47] | +1.96 [+0.35, +3.73] | +4.13 [−0.09, +9.41] | +2.06 [+0.45, +3.78] |
| conv_split_vm − conv_split | +0.23 [−3.90, +4.07] | +1.74 [−0.48, +3.86] | +3.18 [−1.12, +8.73] | +1.95 [+0.08, +3.89] |
| conv_vm − target 단독 | −8.79 [−15.68, −2.55] | −0.92 [−3.56, +1.78] | −0.55 [−6.49, +6.53] | +1.97 [−0.74, +4.91] |
| conv_vm − Small 단독 | −6.61 [−12.49, −1.05] | +2.33 [−0.46, +5.22] | | |
| conv_vm − paper | | | +4.31 [−0.09, +9.71] | +3.16 [+0.97, +5.42] |
| conv_vm − e2e3_ctx_f | | | +2.12 [−1.97, +6.95] | +0.87 [+0.25, +1.62] |

| conv → conv_vm, case별 | Large PUMaVOS | Large M3-VOS | Base+ PUMaVOS | Base+ M3-VOS |
|---|---:|---:|---:|---:|
| 중앙값 Δ | +0.11 | +0.06 | +0.29 | +0.15 |
| +20 넘게 오른 / −20 넘게 내린 case | 4 / 4 | 5 / 1 | 7 / 0 | 5 / 1 |
| 그 밖의 case 평균 Δ | +0.78 | +0.97 | +1.27 | +1.15 |
| target 단독보다 20 넘게 낮은 case | 12 → 12 | 10 → 4 | 3 → 1 | 7 → 5 |

CI는 `vos/summary_{large,base}_{pumavos,m3vos}_gain`의 값이다. Case별 표는 같은 case 파일에서 `experiments/gain_case_breakdown.py`로 셌다.

- 보정은 12개 비교 모두에서 평균 J&F를 올린다(+0.23~+4.13). CI가 0을 넘는 것은 4개다(M3-VOS의 conv 두 개, Base+ M3-VOS의 affine과 split). 상태 MSE를 늘리는 변경이 J&F를 올린다. 5절의 결론처럼 상태 오차의 크기는 J&F를 재지 못한다.
- 평균 이득은 주로 무너짐이 뒤집히는 소수 case에서 온다. Case별 중앙값은 +0.06~+0.29다. ±20 넘게 바뀐 case를 빼도 나머지 case의 평균은 네 집합 모두 +0.8~+1.3이다.
- Large M3-VOS에서는 Large 단독보다 20 넘게 낮은 case가 10개에서 4개로 준다. Conv_vm은 Large 단독과 구별되지 않고(−0.92 [−3.56, +1.78]), Small 단독보다 +2.33 [−0.46, +5.22] 높다.
- Large PUMaVOS에서는 평균 효과가 없다(+0.26). +20 넘게 오른 case(vlog, half_face_2)와 −20 넘게 내린 case(dog_tail, ice_cream)가 4개씩이고, 무너진 case 수는 12개 그대로다. 이 집합의 conditioning record 오차는 대비만 맞춰서는 고쳐지지 않는다. 5절에서 대비 비가 무너진 case와 유지된 case에서 같았던 것과 맞다.
- Base+에서 conv_vm은 학습한 translator와 같거나 높다. M3-VOS에서는 paper보다 +3.16 [+0.97, +5.42], e2e3_ctx_f보다 +0.87 [+0.25, +1.62] 높다. PUMaVOS에서는 각각 +4.31, +2.12이지만 CI가 0을 포함한다. 그 이득 +4.13 중 +2.97은 +20 넘게 오른 7 case에서 오고, 7 case 모두 vlog 영상(객체 3개)이다. 학습 없이 푼 map에 채널별 상수 64개를 더했을 뿐이다.
- Pin5(PUMaVOS 69.02, M3-VOS 65.57)는 M3-VOS에서 conv_vm보다 3.3 높다. Pin5는 전환 뒤 Base+ 자신의 record를 더하는 방식이라 보정과 다른 부분을 고친다. 둘을 함께 쓰는 실험은 하지 않았다.

## 8. 비용

| 단계 | 시간 |
|---|---:|
| Fit 누적: 22,644 case, 세 pair, 모든 후보 | 1,223 s |
| 평가 split 누적: LVOS val 43 s, MOSE val 214 s, M3-VOS 342 s, PUMaVOS 18 s, VOST 45 s | 662 s |
| 풀이: 모든 후보와 alpha | 1.8 s |
| Conditioning record 용량 점검(6,000 case) | 약 21분 |

Optimizer와 epoch 반복이 없다. 비교하면 design review의 e2e 2차 fine-tuning은 MSE 모델에서 시작해 약 2.5시간이 걸렸다.

## 9. 재현성

- J&F에 쓴 map은 `mappers_fp32.pt`(sha256 `f2c4c393…`)다. Fit과 development 누적 직후 풀어 J&F를 먼저 시작했다. 모든 split 누적 뒤의 최종 풀이와 계수 차이는 최대 7.9e-7이다.
- 평가기 `experiments/large_vos_eval.py`는 실행마다 token만 추가했다. 기존 token의 동작은 같다.

| 버전 | sha256 | 실행 |
|---|---|---|
| v1 | `9bfa4d8b…` | Large·Base+ 1차: direct, affine, conv, split, OLV, paper |
| v2 | `947e347e…` | 부분 교체 진단, 대비 보정 |
| v3 | `d22c79be…` | 오차 크기 |
| v4 | `23f93f30…` | 오차 형태 |

- CI는 모두 영상 단위 paired bootstrap(5,000회, seed 7)이다. 한 summary 안의 모든 비교가 하나의 난수열을 차례로 쓴다. 그래서 같은 비교라도 summary의 방법·기준 목록이 다르면 CI 끝이 조금 다르다(이번 표들에서 최대 약 0.6). 각 표의 CI는 해당 `vos/summary_*` 파일의 값이다.
- Summary는 gpu-server에서 `experiments/summarize_all.sh`(env28)로 다시 만든다.

## 10. 한계

- Live J&F는 PUMaVOS(78 case)와 M3-VOS(110 case, 전환 50%)에서만 쟀다. VOST는 상태 수준만 평가했다. Live 평가기에 VOST loader가 없다.
- 진단(부분 교체, 오차 크기, 오차 형태)은 conv가 크게 잃은 27 case에서만 했다. Large 상태를 쓰는 oracle이므로 전달 방법이 아니다.
- 각 설정은 한 번 실행했다. GPU 비결정성 때문에 같은 설정에서도 case 점수가 달라질 수 있다. M3-VOS의 한 case에서는 Small 단독 점수가 63점 달랐다.
- Map은 상태 MSE로만 풀었다. J&F를 목표로 학습하지 않았다.
- 대비 보정은 채널별 보정(vm) 하나만 J&F로 시험했다. 그 평균 이득은 무너짐이 뒤집힌 소수 case에 크게 기대고, 그런 case는 작은 입력 변화에도 뒤집힐 수 있다. 각 설정을 한 번만 실행했으므로 그 일부는 GPU 비결정성과 구분되지 않는다.
- Base+ 비교의 legacy·ridge·e2e 값은 design review 실행에서 가져왔다.

## 11. 파일

| 경로 | 내용 |
|---|---|
| `results.json`, `state_tables.md` | 상태 R² 전체와 alpha |
| `mappers_fp32.pt`, `mappers_fp64.pt` | 선택된 map |
| `vos/summary_*.md`, `.json` | J&F 요약 |
| `vos/<tag>/cases/*.json` | case별 원값(평가기 schema) |
| `vos/cond_record_analysis_large.json` | Conditioning record 오차와 J&F |
| `vos/cond_map_capacity.json` | Conditioning record 용량 점검 |
| `vos/variance_gain.json`, `.pt` | 대비 보정 계수 |
| `../../experiments/` | 적합 `large_closed_form.py`, 평가기 `large_vos_eval.py`, 요약 `summarize_linear_vos.py`·`summarize_all.sh`, 실행 `run_vos_*.sh`, 분석 `cond_record_analysis.py`·`cond_map_capacity.py`·`variance_gain.py`·`gain_case_breakdown.py`, 테스트 `test_large_closed_form.py`·`test_cond_map_capacity.py` |
