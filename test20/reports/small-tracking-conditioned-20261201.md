# SAM 2.1 Small 추적 유지 조건에서의 전환 성능

2026-12-01 · 6방향 평가 후속 분석

**Small과 Target이 각각 객체를 추적하고 있던 케이스에서도 Translator 전환 후 J&F가 낮아졌다.** Target-only 대비 격차는 PUMaVOS에서 Small → Base+ **−5.04점**, Small → Large **−9.04점**이었고, M3-VOS에서는 각각 **−1.35점**, **−2.26점**이었다. 이 결과는 Source가 이미 객체를 놓친 케이스를 제외해도 전환 과정에서 추적 성능이 떨어질 수 있음을 보여준다.

## 평가 범위와 추적 유지 기준

6방향 중 Small이 Source인 두 방향을 분석했다. PUMaVOS는 24개 영상의 26개 영상·객체 쌍에서 25%·50%·75%에 전환한 78건이다. M3-VOS는 471개 영상의 530개 영상·객체 쌍에서 50%에 전환한 530건이다.

Small이 추적을 유지했다고 판정한 조건은 다음과 같다.

1. 전환 프레임과 다음 프레임에 GT 객체가 모두 보인다.
2. 전환 프레임에서 Small의 객체 존재 로그잇이 양수이고 예측 마스크가 비어 있지 않다.
3. 전환 다음 프레임의 Small-only 마스크 IoU가 GT 기준 0.5 이상이다.

전체 케이스에서 공통으로 저장된 프레임별 IoU는 전환 다음 프레임부터 있으므로, 해당 프레임의 Small-only IoU로 전환 시점의 추적 품질을 근사했다. PUMaVOS 50%·75% 전환은 25% 전환 기록의 Small-only 추적에서 전환 프레임 자체의 IoU를 얻을 수 있었다. GT 가시성과 전환 프레임 IoU 0.5만으로 판정해도 두 시점의 포함 목록은 각각 같았다. 표의 제외 건에는 GT 비가시 케이스와 추적 기준에 미달한 케이스가 함께 포함된다.

Small-only와 Target-only는 각각 동일한 첫 GT 마스크에서 시작해 단일 모델로 계속 추적한다. Translator는 전환 시점까지 Small로 추적하고 변환한 메모리를 Target에 주입해 이어간다. 세 방법 모두 전환 다음 프레임부터 영상 끝까지의 동일한 GT 가시 프레임에서 J&F를 계산했다. 영상·객체·전환 시점별 J&F를 같은 비중으로 평균했으며, 차이의 95% 신뢰구간은 영상 단위로 5,000회 재표집해 계산했다.

## Small이 추적을 유지한 케이스

| 데이터셋 | 전환 방향 | 포함 / 전체 | Small-only | Target-only | Translator | 전환 − Target [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| PUMaVOS | Small → Base+ | 60 / 78 | 83.17 | 78.62 | 73.58 | −5.04 [−8.92, −2.02] |
| PUMaVOS | Small → Large | 60 / 78 | 83.17 | 83.53 | 74.28 | −9.25 [−17.45, −2.68] |
| M3-VOS | Small → Base+ | 381 / 530 | 77.91 | 73.95 | 75.78 | +1.82 [+0.24, +3.54] |
| M3-VOS | Small → Large | 381 / 530 | 77.91 | 76.30 | 76.09 | −0.21 [−1.94, +1.59] |

PUMaVOS에서 포함된 60건은 전환 시점별로 25% 22건, 50% 20건, 75% 18건이다. M3-VOS Small → Base+는 이 집합에서 Target-only를 앞섰지만 Small-only는 2.14점 더 높았다.

## Small과 Target이 모두 추적을 유지한 케이스

위의 Small 유지 기준에 더해, 해당 방향의 Target-only도 전환 다음 프레임에서 GT 기준 IoU 0.5 이상인 케이스를 포함했다.

| 데이터셋 | 전환 방향 | 포함 건수 | Small-only | Target-only | Translator | 전환 − Target [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| PUMaVOS | Small → Base+ | 51 | 85.29 | 85.91 | 80.87 | −5.04 [−9.48, −1.52] |
| PUMaVOS | Small → Large | 56 | 84.37 | 85.02 | 75.98 | −9.04 [−17.29, −2.57] |
| M3-VOS | Small → Base+ | 343 | 78.93 | 78.69 | 77.34 | −1.35 [−2.42, −0.38] |
| M3-VOS | Small → Large | 351 | 78.88 | 79.93 | 77.67 | −2.26 [−3.70, −0.87] |

두 단독 모델이 모두 객체를 잡은 조건에서 네 비교의 차이 신뢰구간이 모두 0 아래였다. 따라서 Source의 추적 실패만으로 관측된 격차를 설명하기 어렵다. 이 비교는 동일 영상에서의 전환 전체를 평가하므로, conditioning memory와 object pointer 각각의 기여를 추정하려면 상태 성분을 교체하는 대조 실험이 필요하다.

## 대표 사례

- **`vlog` 객체 2, 50% 전환.** Small의 전환 프레임 IoU는 0.885, 다음 프레임 IoU는 0.909였다. Large-only의 다음 프레임 IoU도 0.909였다. 전환 이후 J&F는 Small-only 85.49, Large-only 66.59, Small → Large Translator 8.39였다. 두 모델 모두 추적 유지 기준을 통과한 전환 실패다.
- **`dog_tail` 객체 1, 75% 전환.** 전환 프레임과 다음 프레임 모두 GT에서 꼬리가 보이지 않아 추적 유지 여부를 판정할 수 없었다. 이전에 Small이 전환 전에 객체를 잃었다고 단정했던 해석을 정정한다. 전환 이후 GT 가시 구간의 J&F는 Small-only 0.00, Large-only 84.67, Small → Large Translator 0.00이었다.

## 원본과 집계 근거

608개 영상·객체·전환 조합의 GT 가시성, Small·Target의 전환 직후 IoU, 포함 판정, 전환 이후 J&F를 보존했다. [케이스별 데이터](small-tracking-conditioned-20261201.json)

서버 원본은 `gpu-server:/home/polar/cmmt-six-direction-training/six-direction-jf-full.vzL8SW/`의 `unseen_eval.py`, `runs/unseen/`, `summary-full.json`이다.
