# test23 — 큰 → 작은 방향 Transformer Translator 학습과 J&F 평가

SAM 2.1의 큰 모델이 쌓은 메모리를 작은 모델용으로 번역하는 Transformer Translator를 6개 방향에서 학습하고, 전환 후 J&F를 PUMaVOS와 VOST에서 쟀다. 전자공학회 논문과 같은 데이터 분할([`../ieie-split/`](../ieie-split/README.md))을 썼다.

**결과 요약.** PUMaVOS에서는 6개 방향 모두 Transformer가 도착(작은) 모델 단독보다 낮았고(50% 전환 기준 5.4~14.0점), Ridge보다는 +1.9~+5.8점 높았다. 번역 없이 마지막 마스크로 도착 모델을 다시 시작하는 방법이 모든 방향에서 Transformer보다 높았다. VOST에서는 방법 사이 차이가 구간 안에 들어 구분되지 않았다. 시드는 하나다.

## 방향

Large→Small, Large→Base+, Base+→Small, Large→Tiny, Base+→Tiny, Small→Tiny. 작은→큰 6방향([`../test20/`](../test20/README.md))의 역방향 6개다.

## 설정

| 항목 | 내용 |
|---|---|
| 모델 | test22의 `TransformerStateTranslator`. 연결층(선형) + Pre-LN attention·FFN 블록 1개. 학습 전 ridge 해에서 시작 |
| 학습 설정 | AdamW, 학습률 3e-4, weight decay 1e-4, 전역 batch 64, 최대 60 epoch, 최소 15 epoch 뒤 조기 종료, seed 7, GPU 2장 DDP |
| 학습 데이터 | 논문 분할의 train 20,541 case (MOSEv2 18,738 + LVOSv2 1,803) |
| 검증 데이터 | 논문 분할의 validation 1,707 case (MOSEv2 993 + LVOSv2 714). 가장 낮은 validation loss의 epoch를 선택 |
| 시험 데이터 | PUMaVOS 24편(26개 객체), VOST val 70편(114개 객체 중 113개 채점). 학습·선택에 쓰지 않음 |
| 전환 시점 | PUMaVOS 25·50·75%, VOST 50%. 객체가 처음 보인 프레임부터 마지막 프레임까지의 구간에서 전환 |
| 지표 | 전환 다음 프레임부터 GT가 보이는 프레임의 J, F, J&F. 객체·전환 시점별 평균 |
| 신뢰구간 | 영상 단위 부트스트랩 10,000회, 95% |

학습 index는 작은→큰 방향의 검증된 index를 뒤집어 만들었다(같은 case와 state 파일, 출발·도착만 교환). 영상의 역할은 `ieie_split.json`에서 가져왔고 MOSEv2 시험 영상 1,110 case는 제외했다.

## 학습 결과

| 방향 | 마지막 epoch | 선택 epoch | validation loss | index content SHA-256 |
|---|---:|---:|---:|---|
| Large→Small | 36 | 33 | 0.4568 | `d37ba9ca…` |
| Large→Base+ | 35 | 34 | 0.4870 | `15ae77cb…` |
| Base+→Small | 29 | 29 | 0.4480 | `2283edb0…` |
| Large→Tiny | 31 | 31 | 0.4422 | `22f7ce88…` |
| Base+→Tiny | 30 | 29 | 0.4084 | `e51ce043…` |
| Small→Tiny | 31 | 31 | 0.3514 | `81941e78…` |

validation loss는 정규화된 공간 MSE와 포인터 MSE의 합이라 방향 사이에 직접 비교할 수 없다(목표 모델마다 메모리의 분산이 다르다). 방향별 index 해시는 `results/directions/*/index_identity.txt`에 있다.

## J&F 결과

**Src**는 출발(큰) 모델 단독, **Tgt**는 도착(작은) 모델 단독, **TF**는 Transformer, **Restart**는 전환 직전 마지막 마스크로 도착 모델을 새로 시작한 결과다. 오른쪽 두 열은 차이와 95% 구간이다.

### PUMaVOS 50% 전환

| 방향 | Src | Tgt | **TF** | Ridge | Restart | TF − Tgt | TF − Ridge |
|---|---:|---:|---:|---:|---:|---|---|
| Large→Small | 74.28 | 72.93 | **66.11** | 62.94 | 72.62 | −6.82 [−14.60, +1.30] | +3.17 [+0.32, +7.81] |
| Large→Base+ | 74.28 | 69.50 | **64.08** | 60.15 | 71.23 | −5.42 [−10.47, −1.65] | +3.93 [+1.25, +7.38] |
| Base+→Small | 69.50 | 72.93 | **64.93** | 63.00 | 72.20 | −8.00 [−16.23, −1.12] | +1.92 [+0.31, +3.97] |
| Large→Tiny | 74.28 | 74.24 | **61.51** | 55.67 | 71.42 | −12.74 [−19.85, −5.73] | +5.84 [+0.35, +12.89] |
| Base+→Tiny | 69.50 | 74.24 | **60.22** | 57.86 | 72.62 | −14.02 [−21.14, −6.91] | +2.36 [−1.01, +6.41] |
| Small→Tiny | 72.93 | 74.24 | **65.71** | 63.74 | 73.71 | −8.53 [−14.07, −3.63] | +1.97 [+0.17, +4.37] |

### PUMaVOS 25% 전환

| 방향 | Src | Tgt | **TF** | Ridge | Restart | TF − Tgt | TF − Ridge |
|---|---:|---:|---:|---:|---:|---|---|
| Large→Small | 76.95 | 76.29 | **67.72** | 62.38 | 73.72 | −8.57 [−16.53, −0.56] | +5.34 [+1.11, +11.44] |
| Large→Base+ | 76.95 | 71.52 | **67.05** | 59.25 | 74.62 | −4.47 [−9.34, −0.82] | +7.81 [+2.26, +16.16] |
| Base+→Small | 71.52 | 76.29 | **65.24** | 63.40 | 73.21 | −11.05 [−20.85, −2.36] | +1.84 [−1.49, +5.72] |
| Large→Tiny | 76.95 | 75.46 | **62.79** | 58.11 | 71.94 | −12.66 [−20.89, −5.11] | +4.68 [−0.37, +10.90] |
| Base+→Tiny | 71.52 | 75.46 | **61.38** | 60.13 | 74.30 | −14.08 [−22.04, −5.92] | +1.25 [−1.88, +4.79] |
| Small→Tiny | 76.29 | 75.46 | **68.33** | 66.44 | 75.65 | −7.13 [−11.92, −2.48] | +1.89 [+0.47, +3.80] |

### PUMaVOS 75% 전환

| 방향 | Src | Tgt | **TF** | Ridge | Restart | TF − Tgt | TF − Ridge |
|---|---:|---:|---:|---:|---:|---|---|
| Large→Small | 73.69 | 69.15 | **64.47** | 62.36 | 67.13 | −4.68 [−13.08, +5.52] | +2.11 [+0.65, +4.09] |
| Large→Base+ | 73.69 | 67.56 | **62.57** | 56.94 | 67.20 | −4.99 [−10.96, −0.77] | +5.63 [+1.52, +10.95] |
| Base+→Small | 67.56 | 69.15 | **63.98** | 62.59 | 68.68 | −5.17 [−14.63, +6.06] | +1.39 [−0.03, +4.35] |
| Large→Tiny | 73.69 | 74.22 | **59.93** | 59.88 | 69.33 | −14.29 [−23.44, −5.40] | +0.05 [−3.89, +4.11] |
| Base+→Tiny | 67.56 | 74.22 | **57.43** | 58.40 | 68.47 | −16.80 [−25.80, −7.38] | −0.98 [−5.79, +3.67] |
| Small→Tiny | 69.15 | 74.22 | **62.51** | 60.99 | 68.69 | −11.72 [−19.89, −4.71] | +1.52 [+0.22, +3.46] |

### VOST 50% 전환

| 방향 | Src | Tgt | **TF** | Ridge | Restart | TF − Tgt | TF − Ridge |
|---|---:|---:|---:|---:|---:|---|---|
| Large→Small | 40.43 | 40.97 | **39.77** | 39.80 | 41.93 | −1.20 [−4.24, +1.60] | −0.02 [−1.37, +1.16] |
| Large→Base+ | 40.43 | 38.20 | **38.93** | 39.21 | 43.48 | +0.73 [−3.04, +4.51] | −0.28 [−1.59, +0.89] |
| Base+→Small | 38.20 | 40.97 | **39.66** | 38.67 | 42.41 | −1.31 [−5.60, +3.09] | +0.99 [−0.56, +2.66] |
| Large→Tiny | 40.43 | 41.47 | **41.19** | 39.32 | 42.41 | −0.28 [−3.49, +3.23] | +1.87 [−0.77, +4.75] |
| Base+→Tiny | 38.20 | 41.47 | **37.44** | 38.36 | 43.67 | −4.03 [−7.75, −0.68] | −0.92 [−2.14, +0.25] |
| Small→Tiny | 40.97 | 41.47 | **41.59** | 40.89 | 44.16 | +0.12 [−3.48, +3.51] | +0.69 [−1.11, +2.63] |

Direct 복사(번역 없이 메모리를 그대로 주입)는 모든 방향에서 PUMaVOS 0~18점, VOST 0~8점이다. J, F 값과 Direct 복사는 `results/directions/*/summary.txt`에 있다.

## 확인된 것

- PUMaVOS에서 Transformer는 6개 방향 모두 도착 모델 단독보다 낮다. 50% 전환에서 구간이 0을 포함하는 것은 Large→Small 하나뿐이다.
- 도착 모델이 Tiny인 방향에서 격차가 가장 크다(−8.5 ~ −14.0점, 50%). Tiny 단독이 PUMaVOS에서 이미 Large 단독과 비슷한 수준이다(74.24 대 74.28).
- Ridge보다는 대체로 높지만 차이가 작다. 75% 전환의 Large→Tiny(+0.05)와 Base+→Tiny(−0.98)는 Ridge와 구분되지 않는다.
- 마지막 마스크로 도착 모델을 다시 시작하는 방법(Restart)이 PUMaVOS의 모든 방향·시점에서 Transformer보다 높다(50%에서 6~12점).
- VOST에서는 모든 방법이 37~44점에 몰려 있고, Transformer와 도착 모델 단독의 차이 중 구간이 0 아래인 것은 Base+→Tiny(−4.03) 하나뿐이다. 구간 폭이 ±3~4점이라 "같다"와 "구분하지 못했다"를 가를 수 없다.

## 아직 확인하지 않은 것

- **PUMaVOS에서만 불충분한 이유.** 기존 분석(`../test21/theory-192d/03_192D_실험결과_보고서.md`, `../test20/reports/translator-failures-20261202.md`)은 PUMaVOS가 처음 등록한 외관 기억(conditioning memory)에 의존하고 이 기록의 포인터가 가장 번역하기 어렵다는 점, 격차가 소수 영상에 몰린다는 점을 보였다. 이번 실험에서 같은 분석(전환 직후 30프레임과 전체 격차 비교, 영상별 집중도)은 서버 접속이 끊겨 실행하지 못했다. 전환 직후 격차가 크면 conditioning 번역 오차, 뒤로 갈수록 벌어지면 누적 drift로 볼 수 있다. case 결과(`results/cases.tar.gz`)에 `*_first30` 값이 들어 있어 바로 계산할 수 있다.
- 방향 사이 순위 차이가 학습 변동인지 구조적 차이인지는 구분하지 못했다. 방향당 시드가 하나다.

## 한계

- 시드 1개, 전환 방식 1개(FIFO 단일 전환), 시험 영상 PUMaVOS 24편·VOST 70편.
- VOST의 객체 하나가 채점되지 않아 113개로 집계했다.
- M3-VOS는 논문 분할에 없어 쓰지 않았다. 작은→큰 6방향(test20)은 M3-VOS와 PUMaVOS로 평가해 시험셋이 다르므로 이 결과와 직접 비교할 수 없다.
- 서버의 기존 six-direction 학습 index에는 MOSEv2 시험 영상 1,110 case와 검증 영상 993 case가 train 역할로 들어 있다(2026-12-13 확인). 작은→큰 방향의 기존 결과와 이번 결과는 학습 데이터가 달라서 같은 조건의 비교가 아니다.

## 파일

- `results/summary/*_summary.json` — 방향별 J, F, J&F와 95% 구간 (전환 시점별)
- `results/directions/<방향>/` — `summary.txt`(표), `COMPLETE.json`(종료 epoch), `training_summary.json`(선택 epoch와 epoch별 validation loss), `train.log`, `index_identity.txt`, `paired_translators.pt`(학습된 번역기, 약 750KB)
- `results/cases.tar.gz` — 객체별 원본 결과. 키 `small`은 **출발 모델(큰 모델)**, `base`는 **도착 모델(작은 모델)**이다(원래 스크립트 이름을 그대로 썼다). 집계 파일의 `transformer-base`는 TF − 도착 모델 단독, `transformer-small`은 TF − 출발 모델 단독이다.
- `results/ieie_split.sha256.txt` — 사용한 분할 파일의 해시
- `scripts/` — 재현용 코드
  - `build_ieie_index.py`(Large→Small), `build_reverse_index.py`(나머지 방향): 작은→큰 index를 뒤집어 분할 적용
  - `queue.sh`: 준비(CPU), 학습, 평가를 방향별로 잇는 대기열
  - `unseen_eval.py`, `jf_eval.py`, `eval-data/`: 평가 코드. 원본에 VOST 지원을 추가함(`patch_eval.py`)
  - `state_training_changes.diff`: 학습 코드(`data.py`, `split_index.py`)에서 원본과 달라진 부분. 큰→작은 방향 허용과 논문 분할의 MOSEv2 검증 역할 허용
  - `summarize_l2s.py`: 집계

## 재현

서버 `~/cmmt-large-to-small-ieie/`에서 실행했다(원본 학습 코드는 `~/cmmt-six-direction-training/source`, commit `0d05c9c`). 이 폴더에 들어 있지 않은 것: 방향별 `index.json`, `ridge.pth`, `training_report.json`(각 약 15MB), 체크포인트(`best.ckpt`, `last.ckpt`).

```bash
cd ~/cmmt-large-to-small-ieie
bash queue.sh prepare   # CPU: index, 데이터 검사, ridge 초기화
bash queue.sh run       # GPU: 방향별 학습 후 PUMaVOS·VOST 평가, 결과는 <방향>/summary.txt
```

학습된 번역기 불러오기는 `vos_memory_inspector.translator_artifact.load_learned_translator(path, 'transformer')`를 쓴다.
