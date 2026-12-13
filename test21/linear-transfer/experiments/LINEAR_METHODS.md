# 선형 변환 개선 후보

## 범위

기존 LVOS·MOSE state-pair의 fit/development 분리, 유효 record occurrence, 공간 위치 전체와 MSE 정의를 유지한다. 두 데이터셋은 각각 별도 계수를 적합한다. 온라인 함수는 bias를 포함한 affine이며, ReLU·attention·kernel·입력별 gating은 사용하지 않는다. 계수는 closed-form으로 구한다.

실험은 다음 두 질문을 분리한다.

1. 입력과 함수 집합을 그대로 두고, 계수 추정 규약만 바꾸면 개선되는가?
2. 같은 source 상태에서 추가 정보를 선형 결합하면 개선되는가?

개선율은 `100 × (기존 선택 Ridge MSE − 후보 MSE) / 기존 선택 Ridge MSE`이다. 기존 보고서의 Direct Copy 대비 감소율과 분모가 다르다.

## 입력을 유지하는 후보

`linear_refinement.py`는 고정된 전체 충분통계를 재사용한다.

| 후보 | 설정 | 추론 시 함수 |
|---|---|---|
| Fine Ridge | alpha 0 및 1e-10~10, 지수 간격 0.25 | XW+b |
| Standardized Ridge | fit의 채널 표준편차로 입력 스케일 조정 후 Ridge | 원래 좌표의 W,b로 병합 |
| PCR | fit 입력 공분산의 상위 고유벡터에 투영해 회귀 | 원래 좌표의 W,b로 병합 |
| Reduced-rank Ridge | 정규화와 W의 rank 제한을 함께 적용 | 원래 좌표의 W,b로 병합 |
| Outputwise Ridge | 출력 좌표마다 alpha를 따로 선택 | 각 해의 열을 하나의 W에 결합 |

평균과 표준편차, 투영 방향, 회귀 계수는 fit에서만 계산한다. Development는 alpha와 rank 선택에 사용한다. 출력 좌표별 선택은 공간 64개, 포인터 256개의 hyperparameter를 선택하므로, 단일 alpha 선택보다 development에 맞춰질 위험이 크다.

표준화는 고정된 fit 통계로 수행한다. 입력마다 norm을 다시 계산하는 벡터 정규화와 다르다. 단순 OLS에 가역적인 좌표 변환을 넣는 것만으로 예측력이 추가되지는 않는다. 정규화의 형태나 유지할 부분공간이 달라질 때 결과가 달라질 수 있다.

같은 입력의 선형 층 여러 개, 고정 residual, 고정 가중치의 선형 ensemble은 모두 하나의 affine 함수로 합쳐진다. 이들의 표현 가능한 함수 집합은 기존의 제약 없는 affine보다 넓지 않다. OLS는 주어진 관측과 가중치에서 training 제곱오차를 최소화한다. 수치 rank cutoff나 development 오차는 별도로 확인한다.

## 입력을 확장하는 후보

`linear_context.py`는 같은 유효 record에서 source 공간 메모리의 평균을 계산한다.

\[
\bar M=\frac{1}{4096}\sum_{h,w}M_{h,w}.
\]

| 후보 | 입력 | 출력 | 계수 수 |
|---|---|---|---:|
| 기존 공간 | M(h,w), 64차원 | 64 | 4,160 |
| 공간+평균 | [M(h,w), mean(M)], 128차원 | 64 | 8,256 |
| 공간+포인터 | [M(h,w), p], 320차원 | 64 | 20,544 |
| 공간+둘 다 | [M(h,w), p, mean(M)], 384차원 | 64 | 24,640 |
| 기존 포인터 | p, 256차원 | 256 | 65,792 |
| 포인터+공간 평균 | [p, mean(M)], 320차원 | 256 | 82,176 |

공간+평균은 다음과 같다.

\[
\widehat M_{h,w}=M_{h,w}A+\bar M B+b.
\]

평균, 행렬 곱, 덧셈만 사용하므로 전체 source 공간 상태에 대한 affine 함수다. 기존의 위치별 64→64 mapper와는 입력 범위가 다르다. 각 record의 `mean(M) @ B + b`를 한 번 계산한 뒤 모든 위치에 더할 수 있다. 확장 입력을 4,096번 복제해 큰 행렬로 만들 필요는 없다.

이웃 위치를 고정 가중치로 섞는 3×3 convolution도 후속 선형 후보가 될 수 있다. 다만 이 문서의 실행 코드는 위 네 가지 입력 확장만 평가한다. 이웃 문맥의 효과와 비용은 아직 측정하지 않았다.

## 적합과 평가

- 원본 pixel-level 충분통계와 record-level `[p, mean(M)]` 충분통계를 결합한다. 고정된 격자의 모든 위치가 같은 가중치를 가지므로 전체 확장 행렬을 만든 것과 같은 Gram/cross 행렬을 얻는다.
- 확장 회귀의 alpha는 기존과 같은 `0, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 1`이다. `lambda = alpha * trace(G) / d`에서 d는 확장 입력 차원이다.
- Fit에서 중심화하고 bias를 복원한다. FP64로 충분통계와 해를 구한다. 원본 pair의 SHA·metadata·유효 record 수를 기존 reader로 검사한다.
- 주 비교는 전체 development 충분통계에서 계산한 FP64 MSE다. 기존 보고서의 FP64 값과 비교한다. BF16 handoff 전체 평가나 VOS 결과로 부르지 않는다.
- FP32 계수를 별도로 저장한다. FP32 계수를 FP64 연산에 넣은 MSE는 저장 정밀도 검사이며 실제 FP32 matmul/BF16 반올림 전체 평가와 구분한다.
- Development는 이미 여러 연구 선택에 사용됐다. 개선은 탐색 결과로 기록하고, 새 독립 test에 일반화된다고 주장하지 않는다. 다음 확인에서는 영상 단위로 분리한 validation/test 또는 fit 내부의 영상 단위 교차검증을 사용한다.
- 기존 실행 결과와 README를 수정하지 않는다. 후보 설정과 결과, checkpoint는 별도 실행 폴더에 저장한다.

## 실행

프로젝트 상위 폴더에서 기존 Python 환경을 사용한다. 첫 명령은 새 출력 폴더가 필요하다. 두 번째 명령은 저장된 record 통계에서 재개할 수 있다.

```sh
sam2/.venv/bin/python -m unittest discover -s linear-transfer/experiments -p 'test_*.py' -v
sam2/.venv/bin/python linear-transfer/experiments/linear_refinement.py --source linear-transfer/runs/closed-form-full-20261026 --output linear-transfer/runs/linear-refinement-NEW
sam2/.venv/bin/python linear-transfer/experiments/linear_context.py --source linear-transfer/runs/closed-form-full-20261026 --output linear-transfer/runs/linear-context-NEW
```

## 참고 근거

- [Mukherjee & Zhu, Reduced Rank Ridge Regression (2011)](https://dept.stat.lsa.umich.edu/~jizhu/pubs/Mukherjee-SADM11.pdf): 정규화와 rank 제한을 결합한 회귀, 식 (9)~(10). 본 실험은 선형 부분만 사용한다.
- [StandardScaler 공식 문서](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html): fit에서 얻은 고정 평균·표준편차와 규제항의 스케일 민감도.
- [Ridge 공식 문서](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html): 출력별 서로 다른 penalty 지원. 본 실험의 alpha는 표본 수와 입력 분산으로 정규화한 자체 규약이다.
- 공간 평균과 포인터를 추가하는 구성은 이번 SAM2 상태 인터페이스에서 제안한 확장이다. 위 논문을 그대로 재현한 구조라고 주장하지 않는다.
