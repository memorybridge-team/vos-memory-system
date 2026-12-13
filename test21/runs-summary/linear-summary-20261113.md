# 선형 실험 정리 (한 장)

작성: 2026-11-13. 자세한 근거는 [closed-form-slb-20261108/REPORT.md](closed-form-slb-20261108/REPORT.md)와 [sb-linear-vs-nonlinear-20261113/README.md](sb-linear-vs-nonlinear-20261113/README.md)에 있다. 이 문서는 "앞으로 무엇을 고려할지"만 남긴다. 파일은 하나도 지우지 않았다.

## 남기는 구조

| 구조 | 내용 | 왜 남기나 |
|---|---|---|
| **conv3_mean + pointer_mean** | 공간 메모리는 3×3 합성곱 + 공간 평균, pointer는 pointer + 공간 평균. 파라미터 123,200개, 학습 없음 | 시험한 선형 구조 중 가장 좋은 상태 R²(Small→Base+ 0.79~0.81). Base+에서 학습한 paper·`tf`와 J&F가 같다 |
| **대비 보정 (vm)** | 출력의 채널별 퍼짐을 키우는 상수 64개. fit 통계로만 정함 | 가장 큰 J&F 향상. Base+ PUMaVOS 64.85 → 68.98, M3-VOS 60.19 → 62.25. Large M3-VOS 63.59 → 65.55 |
| (조건부) feature 경로 | conditioning record만 Small의 backbone feature에서 target memory encoder로 다시 만든다 | Large PUMaVOS에서만 이득(+3.08). Base+는 +1.33(PUMaVOS), +0.20(M3-VOS)로 CI가 0을 포함 |

## 지우는 구조와 이유

| 구조 | 지우는 이유 |
|---|---|
| direct (map 없음) | J&F 0. 하한선일 뿐이다 |
| affine (1×1) | conv보다 낮다(Base+ −1.4 [−2.5, −0.5], M3-VOS −1.5 [−3.0, −0.2]) |
| affine_mean, conv3 | conv3_mean이 둘을 포함하고 R²가 가장 높다. 따로 live J&F를 돌리지 않았다 |
| conv5_mean | Large conditioning record R²가 0.737 → 0.746으로만 오른다. J&F로 시험하지 않았다 |
| split (conditioning/recent 따로 map) | conv와 차이가 없다(Large PUMaVOS −0.25 [−1.90, +0.89], M3-VOS +0.44 [−0.85, +1.59]) |
| strip (no-object 상수 제거) | 상태 R², J&F 모두 변화 없다(PUMaVOS +0.28, M3-VOS −0.30, CI가 0을 포함) |
| pointer만 affine | 어느 쪽이든 J&F 영향이 거의 없다. pointer_mean 하나로 통일 |
| mix, roll, noise, bias, sp_only 등 | 구조가 아니라 원인 진단 도구다 |

## 기억할 숫자 (J&F)

| | Base+ PUMaVOS | Base+ M3-VOS | Large PUMaVOS | Large M3-VOS |
|---|---:|---:|---:|---:|
| target 단독 | 69.53 | 60.28 | 74.98 | 66.47 |
| conv | 64.85 | 60.19 | 65.92 | 63.59 |
| conv + vm | 68.98 | 62.25 | 66.18 | 65.55 |

- 비용: 전체 fit은 GPU 약 17분, fit case 200개면 GPU 9초 / CPU 40초(R² 차이 0.002).
- 비선형과 비교: conv는 MSE로 학습한 비선형과 같다. 선형 + vm은 e2e fine-tuning 모델과 같거나 높다(Base+ M3-VOS는 +0.84 [+0.23, +1.59]).

## 남은 질문 하나

비선형이 필요한지는 "같은 e2e 목표로 학습한 선형 map"과 e2e3_ctx_f를 비교해야 갈린다. 아직 시험하지 않았다.
