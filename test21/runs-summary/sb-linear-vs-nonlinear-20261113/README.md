# Small → Base+ 선형 translator 구축과 비선형 translator 비교

작성: 2026-11-13 (gpu-server 실행, 작업 폴더 `/workspace/linear-transfer-large-20261108`, 결과 폴더 `runs/sb-linear-20261113`)

## 요약

- "Cross-Model KV Cache Transfer"(Heo et al.)의 선형 mapper 절차를 Small → Base+ 메모리 전달에 맞췄다. Paired data, closed-form ridge, 입력 확장(3×3 + 공간 평균), 대비 보정은 2026-11-08 실행에 있었고, 이번에 빠져 있던 "내용이 아닌 항 제거"(strip)와 live J&F를 더했다.
- Strip은 SAM2.1이 "객체 없음" 프레임에 더하는 상수 두 개(공간 메모리의 `no_obj_embed_spatial`, pointer의 `no_obj_ptr`)를 fit 전에 빼고, 추론 때 Base+ 것을 다시 넣는 단계다. 측정해 보니 이 상수는 recent record에만 들어 있었고, conditioning record에는 판정된 경우에도 없었다. 그래서 recent record에만 적용했다.
- **Strip은 거의 효과가 없다.** 상태 R²는 그대로이고(conv3_mean 외부 집합 0.789~0.813, 소수 셋째 자리까지 같거나 0.0001~0.0005 낮음), J&F는 PUMaVOS +0.28 [−0.13, +0.78], M3-VOS −0.30 [−1.00, +0.19]다. 미리 적어 둔 예상과 같다.
- conv에 대비 보정(vm)을 더한 것이 가장 큰 향상이다. M3-VOS에서는 strip 유무와 같다(62.25 vs 62.22). PUMaVOS에서는 strip을 더하면 70.06이 되어 vm만 쓴 68.98보다 +1.08 [+0.07, +2.53] 높지만, 이 차이의 대부분은 영상 하나(vlog)의 한 객체에서 나온다.
- 비선형 translator와 비교하면, 학습 없는 conv는 MSE로 학습한 paper·`tf`와 같다(두 모델이 conv보다 −0.2~−1.1 낮고 CI가 모두 0을 포함). Fine-tuning한 e2e3_ctx_f보다는 낮다(PUMaVOS −2.01 [−3.76, −0.25], M3-VOS −1.19 [−2.73, +0.26]). 대비 보정(strip 포함)을 더하면 e2e3_ctx_f보다 PUMaVOS +3.20 [−1.59, +9.46], M3-VOS +0.84 [+0.23, +1.59] 높다. PUMaVOS의 CI는 0을 포함한다.
- 선형 map이 무너지는 case는 paper·`tf`가 무너지는 case와 대부분 겹친다(순위상관 0.75~0.95). e2e3_ctx_f가 conv보다 나은 평균 차이는 무너진 case를 고쳐서가 아니라 나머지 case를 전반적으로 조금씩 더 잘해서 생긴다.
- 비용: 선형 map은 파라미터 123,200개이고, GPU 0에서 fit case 22,644개의 통계 누적에 1,036초, 풀이에 0.5초가 든다. Fit case 200개(182 영상)만 써도 상태 R²가 0.007 이내로 같고(0.807 vs 0.809), 이때는 GPU에서 9초, CPU 4 스레드에서 40초(메모리 1.25 GB)다.

## 1. 논문 절차와의 대응

| 논문 단계 | 이 실험 |
|---|---|
| 짝 데이터 | State catalog `/workspace/states`의 fit 22,644 case (LVOSv2·MOSEv2 train) |
| Closed-form ridge | `affine`(1×1)과 `conv3_mean`(3×3 + 공간 평균). Pointer는 `affine`과 `pointer_mean`. Alpha는 LVOS validation(development)에서 선택 |
| 입력 확장 (top-k 대응) | `conv3_mean`. 추가로 conditioning record를 Small의 backbone feature에서 Base+ memory encoder로 다시 만든 `fc_trunk3`(live J&F는 이번이 처음) |
| 내용이 아닌 항 제거 (RoPE strip 대응) | **이번 실험.** 3절 |
| 대비 보정 | `vm`: 채널별 상수 64개, fit 통계만으로 정함 (2026-11-08) |
| 비선형 비교 | 이전 실행의 case별 점수를 같은 case로 붙임. 이번에 비선형 모델을 새로 학습하거나 실행하지 않았다 |

## 2. 규약

- Fit: catalog의 `paired_split`이 fit인 22,644 case를 hash 순서로 누적한다. Development(LVOSv2 validation 714 case)는 alpha 선택에만 쓴다. MOSEv2 validation, M3-VOS, PUMaVOS, VOST는 지표만 계산한다.
- FP64 충분통계 → `linear_transfer.regression.solve`. Alpha 후보와 선택 규칙은 2026-11-08과 같다.
- J&F는 design review의 live 평가기와 같은 case를 쓴다. PUMaVOS 78 case(26 객체 × 전환 25/50/75%, 24 영상), M3-VOS 110 case(81 영상, 전환 50%). 점수는 case 평균 ×100이고, CI는 영상 단위 paired bootstrap(5000회, seed 7)이다.
- 평가기는 `experiments_v5/`다. v4 사본에 `strip:` 토큰만 더했고 기존 토큰은 그대로다.

## 3. Strip

### 3.1 방법

SAM2.1은 object score가 양수가 아닌 프레임의 공간 메모리 전체 위치에 상수 벡터 `no_obj_embed_spatial`(64차원)을 더하고, pointer를 상수 `no_obj_ptr`로 바꾼다. 둘 다 모델별 상수이므로 논문의 RoPE처럼 fit 전에 빼고 target 것을 다시 넣는다.

- Fit: 각 모델이 no-object로 판정한 record(pointer가 `no_obj_ptr`와 같다)에서, embedding이 실제로 있다고 확인된 record 그룹에 한해 그 모델의 embedding을 뺀다. Pointer map은 Small과 Base+ pointer가 모두 실제 pointer인 record로만 푼다.
- 추론: 전환 시점에는 Small의 판정만 안다. Small이 no-object로 판정한 record는 Small embedding을 빼고 map을 적용한 뒤 Base+ embedding을 더하고, pointer는 Base+의 `no_obj_ptr`을 그대로 쓴다.
- 확인 기준은 자료를 보기 전에 정했다. 판정한 record와 판정하지 않은 record의 공간 평균 차이 벡터가 embedding의 0.75~1.25배이고 코사인 ≥ 0.9이며, 두 종류가 각각 100개 이상일 것.

### 3.2 측정 (fit hash 순서 2,000 case, 1,347 영상)

| record | 수 | 둘 다 아님 | Base+만 | Small만 | 둘 다 | Small 판정률 | Base+ 판정률 | Small 판정 중 Base+도 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| conditioning | 2000 | 1425 | 547 | 16 | 12 | 1.4% | 27.9% | 42.9% |
| recent | 26489 | 20148 | 378 | 312 | 5651 | 22.5% | 22.8% | 94.8% |

| 모델 | record | 판정 | 미판정 | embedding 배율 | 코사인 | 판정 record 평균의 투영 | 미판정 투영 | strip |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Small | conditioning | 28 | 1972 | 0.005 | 0.012 | 0.209 ± 0.033 | 0.205 ± 0.036 | 유지 |
| Small | recent | 5963 | 20526 | 1.033 | 0.902 | 1.237 ± 0.026 | 0.204 ± 0.035 | 제거 |
| Base+ | conditioning | 559 | 1441 | −0.002 | −0.007 | 0.187 ± 0.029 | 0.189 ± 0.029 | 유지 |
| Base+ | recent | 6029 | 20460 | 1.004 | 0.936 | 1.194 ± 0.030 | 0.191 ± 0.028 | 제거 |

- Recent record에는 embedding이 들어 있다(투영 평균이 판정하지 않은 record에서 약 0.2, 판정한 record에서 약 1.2~1.24). 두 모델의 판정이 94.8%(Small 기준)와 93.7%(Base+ 기준) 일치해서, "Small 판정이면 Base+ 상수를 넣는다"는 추론 규칙이 맞다.
- Conditioning record는 판정된 경우에도 embedding이 없다(판정 여부로 투영 평균이 달라지지 않는다). 그래서 공간 strip은 recent record에만 적용했다. 이 부분은 SAM2 코드를 읽고 예상한 것과 달랐다. 이유는 확인하지 못했다.
- Base+는 conditioning pointer의 27.9%를 `no_obj_ptr`로 판정하는데 Small은 1.4%다(둘 다 판정은 12 case뿐). 이 record는 pointer fit에서 빠진다. 기존 fit(strip 없음)은 Base+ pointer가 `no_obj_ptr`로 바뀐 이 28%를 평균에 섞어 넣었다.
- 평가 split마다 판정률은 다르다. 전체 표는 [tables.md](tables.md)에 있다. Recent record 판정률은 M3-VOS 6.5%(Small)/7.3%(Base+), PUMaVOS 11.0%/15.6%이고, Small 판정 중 Base+도 판정한 비율은 73~84%다(MOSE val 84.2%, LVOS val 75.8%).

### 3.3 상태 복원

"원래 target"은 추론 규칙을 적용한 예측을 원래 Base+ 상태와 비교한 값이다. "embedding을 뺀 target"은 target에서도 embedding을 뺀 내용만 비교한 값이다.

| map | LVOS val (dev) | MOSE val | M3-VOS | PUMaVOS | VOST |
|---|---:|---:|---:|---:|---:|
| 공간 R², 원래 target: direct | −2.420 | −2.620 | −2.315 | −2.600 | −2.246 |
| affine | 0.778 | 0.763 | 0.754 | 0.761 | 0.786 |
| affine + strip | 0.778 | 0.763 | 0.754 | 0.761 | 0.787 |
| conv3_mean | 0.809 | 0.793 | 0.789 | 0.796 | 0.813 |
| conv3_mean + strip | 0.809 | 0.793 | 0.789 | 0.796 | 0.813 |
| 공간 R², embedding을 뺀 target: conv3_mean | 0.805 | 0.778 | 0.787 | 0.793 | 0.810 |
| conv3_mean + strip | 0.811 | 0.797 | 0.791 | 0.800 | 0.816 |
| Pointer R², 원래 target: conv3_mean (pointer_mean) | 0.357 | 0.356 | 0.231 | 0.225 | 0.312 |
| conv3_mean + strip | 0.337 | 0.323 | 0.213 | 0.195 | 0.302 |

- 원래 target 기준 공간 R²는 strip 전후로 사실상 같다(최대 차이 0.0007). Embedding을 뺀 내용으로 보면 strip이 0.004~0.019 높다. 차이가 가장 큰 곳은 판정률이 높은 MOSE validation이다. 그러나 Base+가 받는 것은 원래 상태이고, 판정된 record는 전환 후 6 프레임 안에 bank에서 빠진다.
- Pointer R²는 strip 쪽이 0.01~0.03 낮다. 원래 target에는 Base+가 판정했지만 Small은 판정하지 않은 conditioning pointer(27.9%)가 `no_obj_ptr`로 들어 있는데, strip map은 이를 흉내 내지 않기 때문이다. Live 평가에서 Base+ 자신의 conditioning pointer가 실제 pointer이면 이 차이는 문제가 되지 않는다. 이번에는 그 경로를 따로 확인하지 않았다.
- 검증: strip 없이 다시 누적한 development 통계가 2026-11-08 통계와 정확히 같았다(상대 차이 0, 모든 합계). 이 평가 코드가 낸 plain conv3_mean의 development R² 0.809도 `results.json` 값과 같다.

## 4. Calibration 크기와 비용

Fit case를 hash 순서로 200 / 1,000 / 5,000개만 써서 다시 푼 conv3_mean(strip)의 외부 집합 공간 R²다.

| fit case | 영상 | record | 누적 초 (GPU 0, FP64) | 풀이 초 | LVOS val (dev) | MOSE val | M3-VOS | PUMaVOS | VOST |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | 182 | 2,865 | 9 | 0.1 | 0.807 | 0.791 | 0.787 | 0.795 | 0.812 |
| 1,000 | 786 | 14,375 | 43 | 0.1 | 0.808 | 0.792 | 0.788 | 0.795 | 0.813 |
| 5,000 | 2,418 | 71,609 | 283 | 0.1 | 0.809 | 0.793 | 0.789 | 0.796 | 0.813 |
| 22,644 (전체) | 3,715 | 323,857 | 1,036 | 0.5 | 0.809 | 0.793 | 0.789 | 0.796 | 0.813 |

- 논문의 "500 시퀀스면 충분하다"에 대응하는 결과다. 200 case만 써도 전체와 R²가 0.002 이내로 같다.
- 같은 200 case 누적을 GPU 없이 CPU(4 스레드, Intel Core Ultra 7 270K Plus 서버)로 돌리면 40초(wall 41초, 메모리 최대 1.25 GB)다. 풀이는 원래 CPU다. 이때 서버의 다른 작업 때문에 load average는 약 2였다. 이 시간은 통계 누적이며, 상태 파일(Small과 Base+의 짝)이 이미 있다고 가정한다. 상태를 새로 만드는 비용은 포함하지 않는다.
- 선택된 alpha: 공간은 200 case에서 1e-6, 이후 1e-8이었다. Pointer는 case 수에 따라 1.0, 0.01, 0이었다. 데이터가 적을수록 정규화가 작동한다.

## 5. Live J&F

PUMaVOS 78 case와 M3-VOS 110 case다. `conv`는 2026-11-08 실행의 값을 다시 계산한 대조인데, 188 case 전부에서 이전 값과 소수점 끝까지 같았다(차이의 최댓값 0). 비선형 행(`paper`, `tf`, `e2e3_ctx_f`)과 OLV는 이전 실행의 case별 점수를 같은 case로 붙인 것이다.

### PUMaVOS (78 case, 24 영상)

| 방법 | J&F | Base+ 단독 대비 [95% CI] | conv 대비 [95% CI] | Base+보다 20 넘게 낮은 case |
|---|---:|---:|---:|---:|
| Base+ 단독 | 69.53 | | | |
| Small 단독 | 72.79 | +3.26 [−5.27, +11.42] | +7.94 [+0.90, +15.00] | 4% |
| OLV | 71.51 | +1.98 [−3.12, +7.86] | +6.67 [+2.45, +11.24] | 3% |
| affine | 63.46 | −6.07 [−10.17, −2.78] | −1.39 [−2.47, −0.48] | 6% |
| conv3_mean (conv) | 64.85 | −4.68 [−8.32, −1.82] | | 4% |
| conv + strip | 65.13 | −4.40 [−8.18, −1.31] | +0.28 [−0.13, +0.78] | 4% |
| conv + vm | 68.98 | −0.55 [−6.51, +6.62] | +4.13 [−0.03, +9.42] | 1% |
| conv + strip + vm | 70.06 | +0.53 [−6.18, +8.76] | +5.21 [+0.26, +11.98] | 1% |
| conv + fc_trunk3 | 66.18 | −3.35 [−7.27, +0.02] | +1.33 [−0.42, +2.98] | 6% |
| paper r2 (비선형, 457,216) | 64.66 | −4.86 [−8.38, −2.01] | −0.18 [−1.17, +0.61] | 4% |
| tf (비선형, 185,664) | 64.34 | −5.19 [−9.15, −2.09] | −0.51 [−1.50, +0.34] | 8% |
| e2e3_ctx_f (비선형, fine-tuning) | 66.86 | −2.67 [−6.14, +0.05] | +2.01 [+0.23, +3.77] | 4% |

### M3-VOS (110 case, 81 영상)

| 방법 | J&F | Base+ 단독 대비 [95% CI] | conv 대비 [95% CI] | Base+보다 20 넘게 낮은 case |
|---|---:|---:|---:|---:|
| Base+ 단독 | 60.28 | | | |
| Small 단독 | 63.22 | +2.95 [−0.32, +6.41] | +3.04 [+0.29, +5.92] | 7% |
| OLV | 64.46 | +4.19 [+1.07, +7.52] | +4.28 [+1.87, +6.83] | 5% |
| affine | 58.70 | −1.57 [−4.20, +0.99] | −1.48 [−2.97, −0.21] | 8% |
| conv3_mean (conv) | 60.19 | −0.09 [−2.45, +2.26] | | 6% |
| conv + strip | 59.88 | −0.39 [−2.97, +2.26] | −0.30 [−1.00, +0.19] | 7% |
| conv + vm | 62.25 | +1.97 [−0.72, +4.95] | +2.06 [+0.44, +3.85] | 5% |
| conv + strip + vm | 62.22 | +1.94 [−0.75, +4.89] | +2.03 [+0.41, +3.85] | 5% |
| conv + fc_trunk3 | 60.39 | +0.11 [−1.90, +2.22] | +0.20 [−0.70, +1.11] | 5% |
| paper r2 (비선형) | 59.09 | −1.19 [−3.73, +1.24] | −1.10 [−2.36, +0.06] | 9% |
| tf (비선형) | 59.70 | −0.57 [−3.42, +2.46] | −0.48 [−2.10, +1.15] | 9% |
| e2e3_ctx_f (비선형, fine-tuning) | 61.38 | +1.10 [−1.26, +3.64] | +1.19 [−0.32, +2.75] | 5% |

CI는 [summary_sb_pumavos.json](summary_sb_pumavos.json), [summary_sb_m3vos.json](summary_sb_m3vos.json)에서 왔다. vm 대비 비교는 [summary_sb_vs_vm_pumavos.json](summary_sb_vs_vm_pumavos.json)과 [summary_sb_vs_vm_m3vos.json](summary_sb_vs_vm_m3vos.json)에 있다.

- **Strip.** conv에 더하면 PUMaVOS +0.28, M3-VOS −0.30이고 두 CI가 모두 0을 포함한다. Case별 중앙값은 두 집합 모두 0.00이다. PUMaVOS의 +0.28은 vlog 객체 3의 25% 전환(+14.0)과 객체 2의 50% 전환(+6.6)이 대부분이다. M3-VOS의 −0.30은 `0039_knitting_sweater_3` 객체 1 하나(−33.1)가 만든다. 이 case를 빼면 나머지의 평균 변화는 0.00이다.
- **Strip + vm.** M3-VOS에서는 vm만 쓴 것과 같다(−0.03 [−0.13, +0.08], 최대 변화 3.4점). PUMaVOS에서는 vm만 쓴 것보다 +1.08 [+0.07, +2.53] 높다. 이 평균 차이는 vlog 객체 2의 세 전환(+35.2, +18.8, +12.1)에서 대부분 온다(세 값의 합이 평균 차이의 약 80%). 20점 넘게 바뀐 case 하나(+35.2)만 빼도 나머지 평균 변화는 +0.64로 내려간다. 영상이 하나라서 일반적인 개선으로 읽지 않는다.
- **fc_trunk3.** Base+ target에서 처음 live로 돌렸다. conv 대비 PUMaVOS +1.33 [−0.42, +2.98], M3-VOS +0.20 [−0.70, +1.11]이고 둘 다 0을 포함한다. PUMaVOS의 이득도 vlog 객체 2(+30.4, +17.5)가 크고, 반대로 half_face_2(−17.9), full_face_2(−16.6)가 크게 떨어진다. Base+ 대비 20 넘게 낮은 case는 PUMaVOS에서 3개에서 5개로 늘었다. 상태 R²가 conditioning record에서 0.04 오르는 것이 J&F로 이어지지 않았다. Large target에서 본 것과 같은 방향이다.
- **vm.** 2026-11-08 결과가 재현됐다(PUMaVOS +4.13, M3-VOS +2.06 vs conv).

## 6. Ablation (논문 Table 2 형식)

공간 R²는 원래 target, M3-VOS와 PUMaVOS 상태 지표다. J&F는 위 표다.

| 단계 | 파라미터 | R² M3-VOS | R² PUMaVOS | J&F PUMaVOS | J&F M3-VOS |
|---|---:|---:|---:|---:|---:|
| direct (map 없음) | 0 | −2.315 | −2.600 | 0.01 | 0.80 |
| affine | 69,952 | 0.754 | 0.761 | 63.46 | 58.70 |
| conv3_mean (+ 3×3, 공간 평균) | 123,200 | 0.789 | 0.796 | 64.85 | 60.19 |
| + strip | 123,200 | 0.789 | 0.796 | 65.13 | 59.88 |
| + vm (strip 없이) | 123,264 | 0.789 | 0.796 | 68.98 | 62.25 |
| + strip + vm | 123,264 | 0.789 | 0.796 | 70.06 | 62.22 |

- direct의 J&F는 기준 표 [summary_baseline_pumavos.json](summary_baseline_pumavos.json)에서 가져왔고, M3-VOS는 110 case 중 97 case에서만 있어 그 97 case의 값이다(0.80).
- 상태 R²는 vm이 올리지 않는다(vm은 MSE를 5~9% 늘린다, 7절). J&F가 오르는 것은 이전 보고서와 같은 현상이다.
- 파라미터: conv3_mean = 공간 41,024(640×64+64) + pointer_mean 82,176(320×256+256). affine 69,952는 공간 64×64+64와 pointer 256×256+256 합이다.

## 7. 대비 보정 (strip map)

| map | fit | gain 중앙값 [범위] | 분산비 | MSE 증가 (dev / M3-VOS / PUMaVOS) |
|---|---|---:|---:|---:|
| conv3_mean | plain | 1.12 [1.07, 1.17] | 0.81 | +5.0% / +7.0% / +8.8% |
| conv3_mean | strip | 1.12 [1.07, 1.17] | 0.81 | +5.0% / +7.0% / +8.8% |
| affine | plain | 1.14 [1.09, 1.25] | 0.77 | +5.7% / +7.1% / +9.1% |
| affine | strip | 1.14 [1.09, 1.25] | 0.77 | +5.7% / +7.1% / +9.1% |

Strip을 해도 gain 값은 소수 둘째 자리까지 바뀌지 않는다. gain은 record 평균에서의 편차로 정하므로 상수 embedding이 빠져도 같다.

## 8. 실패 겹침

Case별 (방법 − Base+ 단독)을 비교한다. Spearman 상관의 CI는 영상 단위 bootstrap(5000회)이고, "무너짐"은 Base+ 단독보다 20 넘게 낮은 case다. 전체 표는 [overlap_pumavos.md](overlap_pumavos.md)와 [overlap_m3vos.md](overlap_m3vos.md)다.

| 집합 | 선형 | 비선형 | Spearman [95% CI] | 무너짐 선형 / 비선형 / 둘 다 | 평균 차이 (비선형−선형) | 무너진 case에서 / 나머지에서 |
|---|---|---|---:|---:|---:|---:|
| PUMaVOS | conv | paper | 0.95 [0.86, 0.98] | 3 / 3 / 2 | −0.18 | +0.13 / −0.31 |
| PUMaVOS | conv | tf | 0.87 [0.69, 0.95] | 3 / 6 / 3 | −0.51 | −0.20 / −0.30 |
| PUMaVOS | conv | e2e3_ctx_f | 0.82 [0.65, 0.92] | 3 / 3 / 1 | +2.01 | +0.06 / +1.95 |
| PUMaVOS | conv + vm | e2e3_ctx_f | 0.70 [0.50, 0.86] | 1 / 3 / 1 | −2.12 | −0.49 / −1.64 |
| PUMaVOS | conv + strip + vm | e2e3_ctx_f | 0.62 [0.39, 0.81] | 1 / 3 / 1 | −3.20 | −0.51 / −2.69 |
| M3-VOS | conv | paper | 0.83 [0.71, 0.92] | 7 / 10 / 7 | −1.10 | −0.78 / −0.32 |
| M3-VOS | conv | tf | 0.87 [0.77, 0.94] | 7 / 10 / 7 | −0.48 | −0.88 / +0.39 |
| M3-VOS | conv | e2e3_ctx_f | 0.75 [0.59, 0.86] | 7 / 5 / 4 | +1.19 | +0.46 / +0.73 |
| M3-VOS | conv + vm | e2e3_ctx_f | 0.80 [0.67, 0.89] | 5 / 5 / 5 | −0.87 | +0.02 / −0.89 |
| M3-VOS | conv + strip + vm | e2e3_ctx_f | 0.81 [0.69, 0.90] | 5 / 5 / 5 | −0.84 | +0.02 / −0.86 |

- 보정 없는 conv가 무너지는 case는 paper·`tf`가 무너지는 case와 대부분 같다. M3-VOS에서 conv가 무너지는 7개는 모두 paper·`tf`도 무너진다(paper와 `tf`는 10개씩). 즉 비선형 translator도 같은 case에서 같은 이유로 실패한다.
- e2e3_ctx_f가 conv보다 높은 평균 차이(PUMaVOS +2.01, M3-VOS +1.19)는 PUMaVOS에서 거의 전부(+1.95) 무너지지 않은 case에서 생긴다. 무너진 case를 고쳐서가 아니다. M3-VOS에서는 무너진 case에서 +0.46, 나머지에서 +0.73이다.
- 대비 보정을 더한 선형 map은 비선형과의 상관이 더 낮아진다(0.58~0.81). 보정이 비선형 translator와 다른 방식으로 case를 고친다는 뜻이다. e2e3_ctx_f 대비 평균은 strip 포함 기준으로 PUMaVOS +3.2 [−1.6, +9.5], M3-VOS +0.84 [+0.23, +1.59]이고, 그 차이는 무너진 case가 아니라 나머지 case에서 온다(strip 없이 vm만 쓰면 +2.12 [−1.88, +6.89], +0.87 [+0.26, +1.63]). 무너진 case 수는 PUMaVOS 3 → 1, M3-VOS 7 → 5다.
- Base+ 대비 무너진 case 수(PUMaVOS / M3-VOS): conv 3 / 7, conv + strip 3 / 8, conv + vm 1 / 5, conv + strip + vm 1 / 5, fc_trunk3 5 / 5, paper 3 / 10, tf 6 / 10, e2e3_ctx_f 3 / 5.

## 9. 비용 비교

| | 파라미터 | 학습 또는 fit | 데이터 |
|---|---:|---|---|
| 선형 map (affine / conv3_mean) | 69,952 / 123,200 | GPU 0에서 통계 누적 1,036초 + 풀이 0.5초. 200 case면 9초 (CPU 4 스레드 40초) | Fit 22,644 case (200 case로도 R² 차이 0.002) |
| 대비 보정 | +64 | 영상 1,000개로 편차 통계, 로그 시각상 20초 안팎 | fit만 사용, J&F로 조정하지 않음 |
| paper r2 | 457,216 | 상태 MSE 학습 | 이전 실행 |
| refactor Transformer tf | 185,664 | 상태 loss로 35 epoch, 약 3.4~3.8시간 | `translator-refactor-20261112/runs/sb-tf`의 파일 시각(15:58 → 19:45)과 계획 문서 |
| e2e fine-tuning 계열 | – | Base+를 거치는 fine-tuning. 계획 문서는 1.2~2.5시간으로 적었다 | 이전 실행 |

학습 시간은 서버 파일 시각과 다른 세션의 계획 문서에서 가져온 대략적인 값이고, 이번에 새로 측정한 것은 선형 map 쪽뿐이다. e2e fine-tuning 시간은 로그로 확인하지 못했다.

## 10. 한계

- 비선형 행(`paper`, `tf`, `e2e3_ctx_f`)과 OLV는 다른 실행에서 가져왔다. 같은 case를 영상·객체·전환으로 붙였고, 붙인 실행의 `small`·`base` 값이 이번 실행과 다른 case를 세어 두었다. PUMaVOS 145개 중 1점을 넘는 것은 3개(최대 2.96점), M3-VOS 209개 중 14개(최대 63.29점, `0008_use_measure_3` 객체 1의 Small 단독)다. 모두 `tfjf_*` 실행에서 왔다. 중앙값은 0.01~0.02점이다. 비교는 Base+ 단독 대비 차이로 했고 Base+ 단독 값의 차이는 최대 1.35점이다.
- 설정마다 한 번만 실행했다. `conv` 대조가 이전 값과 완전히 같았으므로 평가기는 이 환경에서 결정적이지만, 다른 조건에서 같은지는 확인하지 않았다.
- 영상 수가 적다(PUMaVOS 24, M3-VOS 81). PUMaVOS의 vm·strip·fc_trunk3 이득은 vlog 객체 2에 크게 기대고 있다.
- `ft`, `ftt`(fine-tuning한 refactor Transformer)는 넣지 않았다. 해당 파이프라인의 `FT_DONE`이 아직 없다.
- 하지 않은 것: 비선형 translator의 학습·실행, 논문의 attention-output cosine과 error concentration 진단(Base+ memory attention에 hook이 필요), VOST live J&F(평가기에 VOST loader가 없다).
- Strip의 conditioning pointer 경로: 이번 live 평가에서 Base+ 자신의 conditioning pointer가 `no_obj_ptr`가 되는 비율은 확인하지 않았다.
- Small만 판정하고 Base+는 판정하지 않은 recent record(312 / 26,489)와 그 반대(378)가 있다. Small이 판정한 record 중 약 5%에서 추론 규칙이 Base+의 판정과 어긋난다.

## 11. 파일

| 경로 | 내용 |
|---|---|
| `mappers_strip_fp32.pt` | Strip map (affine, conv3_mean × shared / cond / rest, pointer map)과 `strip` 상수 블록. `mappers_strip_n{200,1000,5000}_fp32.pt`는 calibration sweep |
| `measure.json` | 3.2절 측정과 strip 결정 |
| `results_strip.json` | Alpha 선택, 소요 시간, sweep |
| `state_eval.json`, `tables.md` | 상태 복원 원값과 표(전체 split, 그룹별) |
| `variance_gain_strip.pt`, `.json` | Strip map의 대비 보정 |
| `summary_sb_{pumavos,m3vos}.json/.md` | 5절 J&F 요약 |
| `summary_sb_vs_vm_*.json/.md` | Strip·fc_trunk3의 vm 대비 비교 |
| `summary_baseline_*.json/.md` | 이번 실행 전에 만든 기준 표 |
| `overlap_*.json/.md` | 8절 실패 겹침 |
| `runs/unseen/base_{pumavos,m3vos}_strip/cases/` | Case별 J&F 원본 |
| `experiments/sb_strip_closed_form.py`, `strip_translate.py` | Strip 누적·풀이·평가와 공통 적용 코드. `test_sb_strip.py`(9개) |
| `experiments_v5/` | `strip:` 토큰을 더한 평가기. `test_strip_token.py`(4개) |
| `experiments/run_sb_strip_fit.sh`, `run_vos_strip_jobs.sh`, `summarize_sb.sh` | 실행 스크립트 |
| `experiments/sb_failure_overlap.py`, `report_sb_tables.py` | 실패 겹침과 표 생성 |
