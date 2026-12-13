# Small→Large 메모리 전환 실험 정리 (2026-11-08 ~ 11-09)

Small로 추적하다가 Large로 바꿀 때, Small의 메모리 상태를 Large가 쓸 수 있게 바꾸는 방법을 실험했다. 이 문서는 그 결과를 한 곳에 모은 목차다. 자세한 내용은 각 폴더의 README에 있다.

## 결론

1. **Base+용 translator는 Large에서 작동하지 않는다.** 논문 Translator r2를 포함한 3개 모두 J&F 0이다. 모델 크기마다 메모리 좌표계가 달라서다(모델 간 cosine 약 0).
2. **Large 상태에 직접 맞춘 선형 map(Wx+b)은 대부분을 복구하지만 부족하다.**
   - PUMaVOS에서 65.9로, Small 단독(72.8)과 Large 단독(75.0)보다 낮다. M3-VOS에서는 63.6으로 Small 단독(63.2)과 비슷하고 Large(66.5)보다 낮다.
   - PUMaVOS 진단에서는 손실이 대부분 conditioning frame memory(프롬프트 프레임의 memory)에서 나왔다. 메모리끼리 바꾸는 map은 이 memory를 R² .75 근처까지만 맞춘다.
3. **Feature 경로는 상태 수준에서 이 한계를 넘지만, J&F 이득은 PUMaVOS에서만 나왔다.**
   - 방법: 완성된 memory를 바꾸는 대신 Small의 image encoder feature를 Large의 frame embedding으로 선형 변환한다. 그다음 Large 자신의 `MemoryEncoder`가 prompt mask와 함께 memory를 만든다.
   - Conditioning frame memory R²: Large .725 → .787, Base+ .813 → .853. 두 데이터셋의 426개 prompt 모두에서 좋아졌다.
   - Live J&F, PUMaVOS: conv보다 +3.08 [+1.35, +5.14]이고, 잘 되던 case를 망치지 않는다.
   - Live J&F, M3-VOS: +0.06 [−0.92, +0.90]으로 이득이 없다. 2 case를 새로 무너뜨렸다.
4. **M3-VOS에서는 contrast gain(conv_vm)이 가장 낫다.** conv보다 +1.96 [+0.29, +3.65]이고 Large와 구별되지 않는다. PUMaVOS에서는 +0.26으로 효과가 없었다. 두 방법은 서로 다른 실패를 고친다.
5. **상태 R²는 J&F를 예측하지 못한다.**
   - PUMaVOS의 남은 격차 중 64%가 vlog 한 영상에서 나온다. 이 영상은 R²가 평균보다 높은데도 추적이 무너진다.
   - M3-VOS에서도 R²는 PUMaVOS만큼 올랐지만 J&F는 오르지 않았다.

## Live J&F (Large target)

| 세트 | case / 영상 | Large | Small | OLV | conv | conv_vm | fc_trunk3 | fc_trunk3 − conv [95% CI] | conv_vm − conv [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PUMaVOS 전체 | 78 / 24 | 74.98 | 72.79 | 73.50 | 65.92 | 66.18 | 69.00 | **+3.08 [+1.35, +5.14]** | +0.26 [−3.68, +3.51] |
| PUMaVOS hard (conv가 크게 잃은 영상) | 27 / 7 | 63.22 | 56.32 | 58.98 | 38.41 | 42.28 | 45.87 | **+7.46 [+4.00, +12.99]** | +3.88 [−6.42, +10.71] |
| M3-VOS (전환 50%) | 110 / 81 | 66.47 | 63.22 | 65.49 | 63.59 | 65.55 | 63.66 | +0.06 [−0.92, +0.90] | **+1.96 [+0.29, +3.65]** |

- CI는 영상 단위 paired bootstrap(5,000회, seed 7)이다.
- PUMaVOS는 전환 25/50/75%를 평균했다.
- Hard 27 case는 conv가 실패한 영상에서 골랐으므로 어떤 대안에든 유리하다. 편향 없는 값은 전체 행이다.
- 평가기는 결정적이다. 같은 case에서 Small·Large·conv·conv_vm 값이 이전 실행과 정확히 같다.

Base+ translator를 Large에 쓴 결과(PUMaVOS 50%, 21 case): Large 76.60, Small 74.96, OLV 76.85, 논문 Translator r2·e2e3_ctx·e2e3_ctx+pin5 모두 0.00.

## 상태 수준 R² (conditioning frame memory, PUMaVOS / M3-VOS)

| target | 메모리 map (conv3_mean) | feature 경로 feat3 | feature 경로 trunk3 |
|---|---:|---:|---:|
| Large | .725 / .716 | .772 / .763 | **.787 / .780** |
| Base+ | .813 / .810 | .844 / .838 | **.853 / .850** |

## 후속: Small→Base+ 선형 translator와 비선형 비교 (2026-11-13)

[sb-linear-vs-nonlinear-20261113/README.md](sb-linear-vs-nonlinear-20261113/README.md). 논문(Heo et al.)의 선형 mapper 절차에서 빠져 있던 no-object 항 제거(strip)를 더하고, Base+ target의 feature 경로(`fc_trunk3`)를 처음 live J&F로 돌려 비선형 translator와 한 표에 놓았다. Strip은 상태 R²와 J&F를 거의 바꾸지 않았고, 선형 map이 무너지는 case는 paper·`tf`가 무너지는 case와 대부분 겹친다. 선형 map은 fit case 200개(GPU 9초, CPU 40초)로도 R²가 거의 같다.

## 용어

| 이름 | 뜻 |
|---|---|
| spatial memory (`maskmem_features`) | memory encoder가 만든 프레임별 memory, 64 × 64 × 64 |
| conditioning frame memory | 프롬프트 프레임(사용자가 객체를 지정한 프레임)의 memory. SAM2 코드의 `cond_frame_outputs` |
| frame embedding (`vision_features`) | image encoder(Hiera trunk + FPN neck)의 출력, 256 × 64 × 64 |
| prompt mask | 프롬프트 프레임에서 객체를 표시한 mask. 실험에서는 GT mask |
| object pointer | 프레임별 객체 요약 벡터 |
| conv | 메모리 선형 map(closed form ridge). Spatial은 3×3 이웃 + 공간 평균을 입력으로 쓰고(`conv3_mean`), pointer는 pointer + 공간 평균을 쓴다(`pointer_mean`) |
| conv_vm | conv 출력의 채널별 편차를 fit 데이터의 분산 비만큼 키운 것(variance matching). MSE 회귀가 대비를 줄이는 것을 보정한다 |
| fc_feat3 / fc_trunk3 | feature 경로. conditioning frame memory만 새로 만들고, 나머지 memory와 pointer는 conv 그대로 쓴다. feat3은 Small neck 출력 3×3, trunk3은 Small Hiera trunk stride 16(3×3) + stride 32를 입력으로 쓴다 |
| OLV | Baseline(`orig_lastvis`). Large에 원래 prompt frame의 GT mask와 Small의 마지막 visible frame mask를 다시 넣는다. 그 두 프레임은 Large가 RGB로 다시 인코딩한다 |
| oracle_cond | 진단용. Large 자신의 conditioning frame memory를 넣은 상한 |

## 실험 목록 (시간순)

| 날짜 | 실험 | 폴더 |
|---|---|---|
| 11-08 | Base+ translator를 Large에 적용, 좌표계 진단, 모델 간 ridge R² | [small-to-large-check-20261108](small-to-large-check-20261108/README.md) |
| 11-08 | Large용 closed-form 선형 map과 손실 진단 (별도 세션) | [closed-form-slb-20261108](closed-form-slb-20261108/REPORT.md) |
| 11-09 | Feature 경로, 상태 R² (Large) + live J&F 전체 | [feat-path-20261109](feat-path-20261109/README.md) |
| 11-09 | Feature 경로, 상태 R² (Base+) | [feat-path-base-20261109](feat-path-base-20261109/README.md) |

## 데이터 위치

서버 경로는 모두 gpu-server다. `W=/workspace/linear-transfer-large-20261108`이다.

| 무엇 | 로컬 (`linear-transfer/runs/` 기준) | 서버 |
|---|---|---|
| Feature map 가중치 | `feat-path-20261109/feature_maps.pt`, `feat-path-base-20261109/feature_maps.pt` (각각 `.sha256`) | `$W/runs/feat-path{,-base}-20261109/feature_maps.pt` |
| 메모리 선형 map, contrast gain | `closed-form-slb-20261108/mappers_fp32.pt`, `closed-form-slb-20261108/vos/variance_gain.pt` | `$W/vos/mappers_fp32.pt`, `$W/vos/variance_gain.pt` |
| Live case 원값 | `feat-path-20261109/live_cases/{pumavos,m3vos}/` | `$W/vos/runs/unseen/large_{pumavos,m3vos}_fcond/cases/` |
| 요약과 CI | `feat-path-20261109/summary_*.{json,md}`, `fcond_full_breakdown.json` | `$W/vos/summary_*.{json,md}` |
| 상태 R² (prompt별) | `feat-path-*/cases.json`, `report.json` | `$W/runs/feat-path{,-base}-20261109/` |
| 로그 | `feat-path-*/logs/`, `small-to-large-check-20261108/logs/` | `$W/logs/`, `$W/logs/vos/` |
| Base+ translator on Large | `small-to-large-check-20261108/` | `/workspace/cmmt-design-review-20261104/{code,runs/unseen/large_pumavos,runs/analysis}` |
| Small·Base+·Large state catalog | 없음 | `/workspace/states` (팀원 kyudo가 만든 Large state 포함) |

## 코드

로컬 `linear-transfer/experiments/`와 서버 `$W/experiments/`가 같다. Live 평가는 서버 `$W/experiments_v4/`를 쓴다(`large_vos_eval.py` v4는 로컬 사본과 같다).

| 파일 | 역할 |
|---|---|
| `feat_path_check.py` | Feature map fit(closed form)과 상태 R² 평가 |
| `feat_vos_eval.py` | Live J&F에 `fcond:<kind>:<inner>` token 추가 |
| `large_vos_eval.py` | Large target live 평가기(`lin:` map, `vm` gain) |
| `run_vos_fcond.sh` | Live J&F 실행(GPU 0 하나) |
| `summarize_linear_vos.py` | 영상 단위 paired bootstrap 요약 |
| `fcond_breakdown.py` | Live 실행의 case별 분석(PUMaVOS·M3-VOS: hard/나머지, 무너진 case, 영상별 격차) |

## 재현 명령 (서버, `cd $W && . /workspace/cmmt-design-review-20261104/env28.sh`)

```bash
python experiments/feat_path_check.py runs/feat-path-20261109 1500 400
```

```bash
python experiments/feat_path_check.py runs/feat-path-base-20261109 1500 400 base
```

```bash
TAG=large_pumavos_fcond NAMES=all experiments/run_vos_fcond.sh
```

```bash
TAG=large_m3vos_fcond DATASET=m3vos NAMES=all FRACTIONS=0.5 MAX_VIDEOS=81 experiments/run_vos_fcond.sh
```

요약 명령은 [feat-path-20261109/README.md](feat-path-20261109/README.md)의 각 절에 있다.

## 하지 않은 것

- Feature 경로 + vm gain 조합. 두 방법이 서로 다른 데이터셋에서 효과가 있어서, 가장 먼저 시험해 볼 조합이다. Feature 경로는 conditioning frame memory만 바꾸므로 recent record에 vm을 걸 수 있다.
- vlog(PUMaVOS)와 M3-VOS에서 새로 무너진 2 case(0006_open_redpen_1, 0020_cut_green_pepper_2)의 원인 분석
- CCA 형태의 gain, end-to-end로 학습한 선형 map
- Base+ target의 feature 경로 live J&F: 2026-11-13에 했다. 결과는 위 후속 절. PUMaVOS +1.33 [−0.42, +2.98], M3-VOS +0.20 [−0.70, +1.11] (conv 대비)
