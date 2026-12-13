# Small → Base+ 선형 메모리 전달 실험

## 1. 목적

기존 SAM2.1 Small·Base+ state-pair를 재사용해, Small의 저장 상태를 Base+ 상태로 얼마나 잘 선형 변환할 수 있는지 확인한다. OLS·Ridge로 affine 계수 W,b를 직접 계산하고 복원 오차를 측정한다. 새로운 SAM2 상태 생성이나 AdamW 반복 학습은 수행하지 않는다.

본 실험은 Cross-Model KV Cache Transfer의 대응 표현 기반 closed-form affine 회귀 원리를 SAM2.1의 메모리 상태 전달에 적용한다. 원 논문이 층·헤드별 K/V를 직접 변환하는 것과 달리, 본 실험은 저장된 공간 메모리와 객체 포인터를 변환하고 Base+의 기존 memory-attention 경로를 사용한다. 따라서 원 논문 전체 mapper의 재현이 아니라, 메모리 인터페이스에 맞춘 방법론적 적용이다. 먼저 상태 복원 가능성을 평가하고, 이후 실제 주입을 통해 후속 분할 품질과 replay 생략 효과를 검증한다.

주요 질문은 다음과 같다.

- OLS와 Ridge가 Direct Copy보다 Base+ 상태를 정확히 복원하는가?
- Ridge 정규화가 development 복원 오차를 줄이는가?
- 공간 메모리와 객체 포인터 각각을 얼마나 잘 예측할 수 있는가?
- 계수 계산과 변환 적용에 드는 시간·메모리 사용량은 얼마인가?

맥북에서는 저장된 state-pair를 이용해 회귀 적합과 상태 복원 평가를 수행한다. 후속 실험에서는 변환한 메모리를 Base+에 주입해 실제 분할 품질을 평가한다.

### 레퍼런스와의 관계

| 항목 | Cross-Model KV Cache Transfer | 본 실험 |
|---|---|---|
| 변환 대상 | Attention의 K/V cache | 저장된 공간 메모리와 객체 포인터 |
| 변환 함수 | `X @ W + b` | 동일한 affine 형태 |
| 대응 데이터 | 같은 입력 token sequence의 source·target KV | 같은 영상·객체·프레임에 대응하는 Small·Base+ 상태 |
| 계수 추정 | 중심화 후 closed-form ridge, bias 복원 | 같은 원리의 OLS·Ridge |
| Mapper 구성 | 선택한 source layer들의 모든 KV head를 연결해 target layer·head별로 예측 | 공간·포인터별 mapper를 모든 위치·객체·record에 공유 |
| 적용 목적 | Target prefill 생략 | Target의 과거 프레임 replay 생략 |
| 최종 평가 | 후속 생성 성능 | 후속 분할 성능 |

원 논문 §3.1의 식 (3), (4)처럼 중심화한 데이터로 weight를 구하고 `b = mean(Y) - mean(X) @ W`로 bias를 복원한다. 논문의 linear mapping과 본 실험의 변환은 bias를 포함하므로 엄밀하게는 affine이다.

원 논문은 §2.3에서 OLS를 선형 관계 탐색에 사용하고, §3의 전달 mapper에는 Ridge를 사용한다. 현재 실험에서는 Direct Copy·OLS·Ridge를 비교해 저장 상태의 선형 예측 가능성을 확인한다.

## 2. 데이터

LVOS와 MOSE의 Small → Base+ state-pair를 사용한다. 각 데이터셋은 선택 manifest의 모든 pair가 준비된 경우에만 실험 입력으로 사용한다.

Pair 하나는 같은 영상·객체·전환 시점에 대응하는 Small 상태와 Base+ 상태의 묶음이다. 각 상태에는 공간 메모리, 객체 포인터와 record를 식별하는 metadata가 포함된다.

두 모델의 독립 rollout으로 생성한 pair라면, 같은 영상·객체·프레임에서도 과거 예측 mask와 추적 이력이 다를 수 있다. 이 조건에서 mapper는 표현 좌표 차이와 추적 이력에서 생긴 상태 차이를 함께 적합한다. 따라서 해당 실험을 순수한 좌표계 정렬만으로 설명하지 않으며, pair의 생성 조건을 실험 조건에 포함한다.

| 데이터 | 위치 |
|---|---|
| LVOS | `../state-pairs-runpod-200GB/data/lvos/cache/{fit,development}/` |
| MOSE | `../state-pairs-runpod-200GB/data/mose/cache/{fit,development}/` |
| 기존 LVOS 비교 index | `../runpod_comparison_evidence/20261004_corrected/index/raw_index.json` |

기존 LVOS 비교 조건의 데이터 규모는 다음과 같다.

| 구분 | 영상 | Pairs | 유효 record occurrences |
|---|---:|---:|---:|
| Fit | 347 | 1,488 | 23,808 |
| Development | 73 | 315 | 5,040 |

데이터 사용 규칙:

- 기존 fit/development 영상 분리를 유지한다.
- 비교하는 적합 방법에는 동일한 fit/development 구성과 관측 가중치를 적용한다.
- Fit으로 평균·정규화 통계·회귀 계수를 계산하고, development로 하이퍼파라미터를 선택한다.
- 공간은 유효 record마다 64×64 위치 전체를 사용한다. 포인터는 record당 한 벡터를 사용한다.
- Padding은 제외하고, 여러 snapshot에 반복된 record occurrence는 유지한다.
- LVOS와 MOSE의 development 결과는 데이터셋별로 보고한다.

## 3. 변환 구조

두 SAM2 모델의 가중치는 고정한다. 공간 메모리와 객체 포인터에 각각 독립적인 affine 변환을 적용한다.

```text
M_hat[h, w] = M_source[h, w] @ W_M + b_M
p_hat      = p_source @ W_p + b_p
```

| 항목 | 공간 메모리 | 객체 포인터 |
|---|---|---|
| 상태 형상 | `[B, O, K, 64, 64, 64]` | `[B, O, K, 256]` |
| 변환 차원 | 64 → 64 | 256 → 256 |
| 입력 dtype | BF16 | FP32 |
| 적용 단위 | 각 공간 위치 | 각 record |

`B`, `O`, `K`는 각각 batch, object, record 수다. 공간 tensor의 마지막 세 축은 channel, height, width다.

공간 메모리 `M`과 객체 포인터 `p`는 각각 논문의 K와 V에 대응하는 항목이 아니다. 둘 다 Base+ memory-attention의 입력을 구성하는 저장 상태다. Base+는 이 입력을 받아 attention 내부에서 K/V projection을 수행한다. 본 실험의 전달 인터페이스는 memory-state transfer로 정의한다.

Weight와 bias를 합친 파라미터 수는 69,952개다. 모든 위치·객체·record에 같은 mapper를 공유한다. Frame index, object ID, conditioning, validity 등은 그대로 유지한다.

모델 크기, memory selection 정책, 입력 해상도, 위치 정보 처리, handoff dtype은 적합 방법 간 동일하게 적용한다.

### Source layer 선택과 위치 정보

원 논문의 top-k는 target layer별로 예측력이 높은 source layer들을 선택하는 절차다. 본 실험의 입력은 layer별 KV가 아닌 저장된 `M`, `p`이며, SAM2의 각 memory-attention layer에는 같은 memory 입력이 전달된다. 따라서 현재 인터페이스에는 논문의 cross-layer selection에 직접 대응하는 축이 없다. 상태 형상의 `K`는 record 수이며, 과거 record 선택을 논문의 top-k layer 선택으로 해석하지 않는다.

원 논문은 RoPE가 적용된 source key에서 RoPE를 제거하고 content 공간에서 매핑한 뒤 target RoPE를 적용한다. 본 실험은 RoPE가 적용된 attention key가 아니라 저장된 공간 메모리와 객체 포인터를 변환한다. SAM2의 RoPE는 attention 내부의 projection 이후 query/key에 적용되므로 `maskmem_features`에 inverse RoPE를 적용하지 않는다.

별도로 조립되는 위치 encoding은 회귀 대상으로 삼지 않으며, target의 기존 위치 정보 처리 경로를 사용한다. 이는 특징 자체에 위치 관련 정보가 전혀 포함되지 않는다는 의미는 아니다.

## 4. 비교 방법

| 방법 | 계수 추정 방식 | 비교 목적 |
|---|---|---|
| Direct Copy | `W=I`, `b=0` | 변환 전 상태 차이의 기준 |
| OLS-affine | 정규화 없는 최소제곱 | Closed-form 적합의 효과 |
| Ridge-affine | L2 penalty를 포함한 최소제곱 | 정규화의 효과 |

OLS·Ridge의 함수 형태는 `X @ W + b`로 같다. 차이는 계수를 구할 때 정규화 penalty를 적용하는지다. 기존 pair에서 충분통계를 구하고 선형 방정식을 풀며, optimizer와 epoch 반복을 사용하지 않는다. 통계적 의미의 계수 적합은 필요하다.

기존 AdamW checkpoint는 필요할 때 추가 참조로 사용할 수 있다. 이 경우 모델·구조·원본 index·선택 epoch·checkpoint hash가 맞는지 확인한다. 파일이 없거나 조건이 다르면 비교를 생략하며 새 AdamW 학습으로 대체하지 않는다. 기본 자동 실행에는 AdamW 비교가 포함되지 않는다.

## 5. Closed-form 설정

각 성분의 source와 target을 행렬 X, Y로 두고 fit 평균으로 중심화한다.

```text
mu_X = mean(X_fit)
mu_Y = mean(Y_fit)
Xc = X_fit - mu_X
Yc = Y_fit - mu_Y

G = Xc.T @ Xc / N
C = Xc.T @ Yc / N
lambda = alpha * trace(G) / source_dimension

(G + lambda * I) @ W = C
b = mu_Y - mu_X @ W
```

목적함수는 `(1/N) * ||Xc W - Yc||²_F + lambda * ||W||²_F`다. Bias에는 penalty를 적용하지 않는다. Alpha가 0이면 OLS다.

### 논문과의 정규화 규약 차이

원 논문 §3.1은 표본 수로 나누지 않은 Gram 행렬에 기본 `lambda_paper=0.01`을 적용한다. 본 실험은 `N`으로 나눈 Gram 행렬과 입력 분산에 따라 정규화 강도를 설정한다.

```text
논문:    (Xc.T @ Xc + lambda_paper * I) @ W = Xc.T @ Yc
본 실험: (Xc.T @ Xc / N + lambda_ours * I) @ W = Xc.T @ Yc / N

같은 관측·전처리·가중치에서:
lambda_paper = N * lambda_ours

본 실험의 규약:
lambda_ours = alpha * trace(G) / source_dimension
```

`N`은 각 회귀 성분의 관측 수이므로 공간과 포인터에서 다르다. 회귀의 함수 형태와 closed-form 적합 원리는 원 논문을 따르지만, 정규화 강도는 별도의 규약으로 정한다. 따라서 논문의 `lambda=0.01` 설정을 그대로 재현한 실험으로 표기하지 않는다.

| 항목 | 제안 설정 |
|---|---|
| Alpha 후보 | `0, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1` |
| 선택 기준 | 공간·포인터 각각 development MSE 최소값 |
| 동률 처리 | 상대 오차 1e-8 이내이면 작은 alpha |
| OLS 풀이 | Gram 고유값의 상대 cutoff 1e-12를 사용한 최소노름 해 |
| Ridge 풀이 | Cholesky 또는 선형 시스템 풀이 |
| 충분통계·solve dtype | FP64 |
| 저장할 mapper dtype | FP32 |
| Handoff dtype | 공간 BF16, 포인터 FP32 |

공간과 포인터의 alpha는 독립적으로 선택한다. 선택 후 development를 fit에 합쳐 재적합하지 않는다. Ridge penalty와 AdamW weight decay는 서로 다른 규약으로 취급한다.

## 6. 맥북 계산 방식

전체 관측 행렬을 메모리에 올리지 않고, CPU에서 chunk 단위로 충분통계를 누적한다.

1. 유효 record의 공간 벡터와 포인터를 읽는다.
2. FP64로 chunk별 평균·공분산·교차곱을 계산하고 병합한다.
3. 저장한 충분통계로 OLS와 각 alpha의 Ridge 계수를 구한다.
4. Development에서 공간·포인터의 alpha를 각각 선택한다.
5. 선택한 mapper를 FP32로 저장한다.

기존 LVOS fit의 공간 관측은 97,517,568행이다. 공간 회귀의 Gram 행렬은 64×64, 포인터 회귀는 256×256이므로 충분통계를 사용하면 전체 X/Y를 저장하지 않아도 된다.

동일한 관측과 가중치를 누적하면 streaming 방식은 전체 X/Y를 구성했을 때와 수학적으로 같은 회귀 문제를 푼다. 충분통계 누적은 계산 방식의 변경이며 mapper 구조를 바꾸지 않는다.

## 7. 평가 지표

| 평가 항목 | 측정 내용 |
|---|---|
| 상태 복원 | 공간·포인터별 MSE, cosine, variance-weighted R² |
| 기존 loss와의 비교 | 각 성분의 fit-target RMS²로 정규화한 MSE |
| 정밀도 영향 | FP64 해, FP32 출력, BF16 공간 출력의 오차 |
| 수치 특성 | 선택 alpha/lambda, rank, condition diagnostics |
| 오프라인 비용 | 데이터 읽기, 충분통계 누적, solve, development 선택, export 시간과 peak memory |

Fit과 development 결과를 각각 보고한다. R²는 전체 SSE와 target centered second moment로 계산한다. 비용에는 충분통계 누적과 하이퍼파라미터 선택 비용을 포함한다.

평가 단계별로 판단할 수 있는 내용은 다음과 같다.

| 단계 | 판단할 내용 |
|---|---|
| 저장 상태 복원 | Small 상태로부터 Base+ 상태를 affine으로 예측할 수 있는 정도와 성분별 예측 난도 |
| 실제 상태 주입 후 VOS | Base+의 추적 지속 성능, 공간·포인터 변환의 분할 기여도, replay 생략 효과 |

성분별 예측 난도는 normalized MSE와 R² 등을 사용해 비교한다. 공간만·포인터만·둘 다 변환했을 때의 분할 중요도는 실제 VOS 결과로 판단한다. 원 논문 §4.5에서도 calibration R²만으로 후속 성능을 설명할 수 없음을 분석하므로, 상태 복원 지표만으로 전달 성공을 판정하지 않는다.

이번 실행은 closed-form 계수 계산 비용을 기록한다. 기존 AdamW 기록과 환경·데이터가 다르면 직접적인 속도 향상 비율을 주장하지 않는다.

## 8. 후속 실험

- 성분 분석: 공간만 변환, 포인터만 변환, 둘 다 변환.
- 구조 분석: bias-free 재적합, 채널별 diagonal-affine.
- Calibration 축소: LVOS fit 16 → 64 → 128 → 전체 347영상, seed 7·17·27의 nested subset.
- 공간 표본 축소: record당 128 / 512 / 4,096개 위치. 영상 수 축소와 별도 실험으로 수행.
- VOS 평가: Small-only, Base+-native, Direct Copy, AdamW-affine, OLS-affine, Ridge-affine 비교.

VOS 평가에서 switch는 source가 처리하는 마지막 프레임이다. 주 전환 지점은 영상의 50%로 제안하며, 첫 프레임 GT prompt만 사용한다. 전환 이후 annotated suffix의 영상 균등 J&F를 주 지표로 하고 visible-only 품질과 absent false positive를 함께 보고한다.

Ridge−AdamW의 허용 손실 1.0 J&F point와 영상 단위 paired bootstrap 5,000회는 후속 VOS 평가의 제안 설정이다. 상태 복원 오차와 실제 후속 분할 품질은 각각 평가한다.

## 9. 환경과 실행

전체 실행과 중단 후 재개·감독 절차는 [LUNA_RUNBOOK.md](LUNA_RUNBOOK.md), 전달할 실행 요청은 [LUNA_START_PROMPT.md](LUNA_START_PROMPT.md)에 있다.

Python 3.10 이상과 `requirements.txt`의 PyTorch·NumPy를 사용한다. `run.sh`는 프로젝트 `.venv`를 우선 사용하며, 해당 환경에 의존성이 없으면 기존 `../sam2/.venv`를 사용한다. 다른 환경은 `LINEAR_TRANSFER_PYTHON`으로 지정할 수 있다.

아래 명령은 `linear-transfer` 폴더에서 실행한다.

```bash
# 독립 가상환경 설치
bash setup.sh

# 실행 환경과 테스트
bash run.sh environment
bash run.sh test
```

LVOS와 MOSE는 각각 독립적으로 적합한다. 두 설정은 동일한 회귀·정밀도 규약을 사용한다. MOSE 입력 범위는 다운로드 manifest에서 선택한 pair 전체이며, 공식 데이터셋 전체와 동일한 범위라고 가정하지 않는다.

```bash
# 실제 pair의 직접 풀이·streaming·gradient 목적함수 비교
bash run.sh diagnose --config configs/lvos.json --output runs/lvos-diagnostics.json

# 먼저 각 split에서 2개 영상의 모든 pair/record로 실행 경로 확인
bash run.sh fit --config configs/lvos.json --output runs/lvos-smoke --smoke-videos 2
bash run.sh evaluate --selection runs/lvos-smoke/selection

# 전체 LVOS 적합과 상태 복원 평가
bash run.sh fit --config configs/lvos.json --output runs/lvos-full
bash run.sh evaluate --selection runs/lvos-full/selection

# 전체 선택 MOSE 적합과 상태 복원 평가
bash run.sh fit --config configs/mose.json --output runs/mose-full
bash run.sh evaluate --selection runs/mose-full/selection
```

`fit`은 충분통계 누적, 성분별 alpha 선택, FP32 mapper export를 수행한다. `evaluate`는 실제 pair를 다시 읽어 Direct/OLS/Ridge의 FP64·FP32·handoff 출력에서 MSE·cosine·R²를 계산한다. `--split development`로 development만 평가할 수 있다. Smoke 결과는 전체 데이터 실험과 구분해 저장한다.

```bash
# 같은 코드·환경·입력·설정으로 충분통계 누적 재개
bash run.sh fit --config configs/lvos.json --output runs/lvos-full --resume

# 원본 pair를 다시 읽지 않고 새 alpha 후보 평가
bash run.sh select --run runs/lvos-full --output runs/lvos-alpha-sweep \
  --alphas 0 1e-6 1e-4 1e-2 1

```

`evaluate`도 같은 출력 경로에 `--resume`을 붙여 재개할 수 있다. `campaign preflight`는 입력·환경·수치 검사를 수행한다. `campaign run`은 LVOS 적합→평가→MOSE 적합→평가의 4단계만 실행한다. 실행 중복 방지 잠금과 단계별 완료 검사를 적용하며 `campaign status`로 현재 단계를 조회한다. 학습용 CLI는 별도 기능으로 남아 있으나 이번 실험에서는 호출하지 않는다.

### 설정과 산출물

- `configs/lvos.json`, `configs/mose.json`: 데이터 경로, alpha 후보, Gram rank cutoff, CPU thread 수, chunk 크기.
- `src/linear_transfer/`: pair reader, 충분통계·solve, mapper, 상태 평가, AdamW 비교, CLI.
- `tests/`: 수치 풀이, 직렬화, padding·metadata, split 분리, 재개, 적합·평가 경로 테스트.
- `runs/<run>/protocol.json`, `data_manifest.json`: 실행 설정·코드·입력 식별 정보.
- `runs/<run>/stats/`: 재사용 가능한 fit/development FP64 충분통계.
- `runs/<run>/selection/`: alpha sweep, FP32 `.pt`/`.npz` mapper, FP64 해와 복원 지표.
- `runs/<run>/selection/evaluation/`: 실제 출력 정밀도별 지표 JSON·CSV.

상세 점검 이력과 실행 결과는 각 run의 산출물에 보존한다. 기존 결과 폴더는 덮어쓰지 않는다. Closed-form mapper는 `optimizer_steps=0`과 `fit_method`를 명시하며, source/target 기록의 생성 이력이 불명확하면 provenance에 그대로 표시한다.

## 10. 참고 문헌

- [Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse](../paper/Cross-model_KV_Cache_Transfer.pdf): §2.3, §3.1 및 식 (3)·(4), §4.5.
