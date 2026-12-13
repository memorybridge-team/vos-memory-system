# 3. 데이터

## 출처와 split

- 학습용 비디오 데이터셋 두 곳(MOSEv2 train, LVOS v2 train)에서 만든 case입니다. 평가용 데이터셋의 state는 샌드박스에 없습니다.
- 한 비디오에서 여러 객체와 여러 switch frame을 뽑았으므로 case끼리 상관이 큽니다. `train`/`dev`는 **비디오 단위**로 나눴습니다(비디오의 약 5%가 dev).
- `mini_train`(250개 비디오), `mini_dev`(60개 비디오)는 빠른 시험용 부분집합입니다(`data/splits/`).

| split/dataset | cases | videos |
|---|---|---|
| dev/LVOS v2 | 63 | 17 |
| dev/MOSEv2 | 1018 | 155 |
| train/LVOS v2 | 1740 | 403 |
| train/MOSEv2 | 19823 | 3140 |

## case 구성

| 기록 수 K | cases |
|---|---|
| 5 | 263 |
| 6 | 408 |
| 7 | 828 |
| 8 | 422 |
| 9 | 977 |
| 10 | 470 |
| 11 | 884 |
| 12 | 368 |
| 13 | 1085 |
| 14 | 496 |
| 15 | 848 |
| 16 | 15595 |

- case당 conditioning 기록 수: {'1': 22644}
- case당 `spatial_used` 기록 수: {'5': 263, '6': 408, '7': 21973}
- switch frame(런타임, 100 단위 구간, 20 = 2000 이상): {'0': 20476, '1': 1464, '2': 374, '3': 188, '4': 59, '5': 33, '6': 15, '7': 11, '8': 6, '9': 6, '11': 3, '12': 3, '14': 2, '16': 1, '19': 1, '20': 2}
- `spatial_used`/`pointer_used`를 정확히 계산할 수 있는 case: 22644 (나머지는 conditioning 기록이 여럿이라 모든 기록을 사용 중으로 표시)

## 모델별 통계 (train split, valid 기록)

| model | spatial RMS | pointer RMS | source presence > 0 비율 |
|---|---|---|---|
| tiny | 0.8714 | 0.7204 | 0.790 |
| small | 1.0044 | 0.6998 | 0.788 |
| base_plus | 0.8040 | 0.6350 | 0.788 |
| large | 1.4396 | 0.5480 | 0.788 |

채널별 평균과 표준편차(spatial 64채널, pointer 256차원)는 `data/stats.json`의 `models`에 있습니다. RMS는 state loss의 정규화 scale입니다.

## 학습하지 않는 기준선 (state loss)

`copy`는 source state를 그대로 넘긴 값, `target_mean`은 target의 train 채널 평균을 모든 위치에 넣은 값입니다. 모두 0으로 예측하면 약 2.0입니다.

| direction | copy (train) | copy (dev) | target_mean (dev) |
|---|---|---|---|
| tiny->small | 3.8047 | 3.6547 | 1.3210 |
| tiny->base_plus | 4.6518 | 4.4730 | 1.3880 |
| tiny->large | 4.1183 | 3.9058 | 1.4603 |
| small->base_plus | 4.7603 | 4.6027 | 1.3880 |
| small->large | 4.3482 | 4.1331 | 1.4603 |
| base_plus->large | 3.5982 | 3.4205 | 1.4603 |

각 값의 spatial/pointer 분해는 `data/stats.json`의 `copy_and_mean_baselines`에 있습니다.

## 주의

- spatial은 bfloat16으로 저장되어 있습니다. 로더가 float32로 바꿉니다.
- 같은 비디오와 객체의 case들은 switch frame만 다르고 conditioning 기록은 같은 프레임(같은 prompt)입니다.
- 데이터는 약 635 GB입니다. 전부 메모리에 올릴 수 없으니 로더와 샘플링을 설계에 맞게 고르세요.
