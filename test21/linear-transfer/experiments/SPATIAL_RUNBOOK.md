# 3×3 선형 변환 실행 준비

현재 요청 범위는 코드와 실행 준비다. 아래 명령은 실행 예시이며, 사용자가 실험 실행을 다시 요청한 뒤 사용한다. 이 문서를 읽는 것만으로 실행하거나 재개하지 않는다.

## 준비된 코드

- `linear_spatial.py`: 전체 위치의 충분통계 누적, 두 후보의 closed-form 적합, FP32 export, 비교 보고서 생성.
- `test_linear_spatial.py`: 수치·테두리·출력·streaming·재개 검증.
- 기존 pair reader, 원본 manifest, 기존 affine·공간 평균 실험 결과를 재사용한다.

## 비교할 두 후보

\[
\widehat M_{h,w}=\sum_{(dy,dx)\in\{-1,0,1\}^2} M_{h+dy,w+dx}W_{dy,dx}+b.
\]

두 번째 후보는 위 식에 `mean(M) @ B`를 추가한다. 평균은 각 유효 record의 padding 전 64×64 source 공간 메모리에서 구한다.

| 항목 | 3×3 | 3×3 + 전체 평균 |
|---|---:|---:|
| 회귀 입력 차원 | 576 | 640 |
| 출력 차원 | 64 | 64 |
| 공간 계수 수 | 36,928 | 41,024 |
| 기존 포인터 포함 전체 계수 | 102,720 | 106,816 |

0 padding, stride 1, dilation 1이다. 테두리를 포함한 모든 4,096개 위치를 사용한다. Padding record는 제외하고 반복 record occurrence는 유지한다. 포인터는 기존 선택 Ridge를 유지한다. 활성화 함수나 입력별 gating은 없다.

## 적합·평가 규약

- LVOS·MOSE는 각각 별도 mapper를 적합한다. 원본 fit/development 영상 분리를 유지한다.
- Fit에서 평균을 계산하고 FP64로 충분통계·solve를 수행한다. Bias는 복원하며 규제하지 않는다.
- `G = Xc.T @ Xc / N`, `lambda = alpha * trace(G) / d`.
- Alpha 후보: `0, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 1`.
- 두 후보의 alpha는 각각 development MSE로 선택한다. 상대 동률 허용치는 `1e-8`이다.
- 기존 affine, 기존 affine+전체 평균, 3×3, 3×3+전체 평균을 같은 전체 development FP64 MSE로 비교한다.
- 전체 FP32/BF16 출력 평가와 SAM2 주입·VOS 추론은 이 실행에 포함하지 않는다.
- Development를 반복해서 사용한 탐색 결과다. 독립 test 개선이나 통계적 유의성을 주장하지 않는다.

## 환경과 데이터

프로젝트 상위 폴더 `/Users/rokpolar/Documents/종프2`에서 실행한다. Python은 기존 `sam2/.venv/bin/python`이다. 새 패키지를 설치할 필요가 없다.

입력은 다음 두 실행 폴더다.

- `linear-transfer/runs/closed-form-full-20261026`
- `linear-transfer/runs/linear-context-20261026`

원본 cache 위치는 위 실행의 `protocol.json`, `data_manifest.json`에서 읽는다. 두 후보는 640차원 통계를 공유하므로 pair를 한 번 읽는다. 같은 lag의 교차곱과 정확한 테두리 보정으로 계산량을 줄인다. 위치 샘플링이나 근사 공분산은 사용하지 않는다.

CPU worker는 4개, Torch thread는 1개다. 읽기는 직렬로 수행하고 통계 계산만 병렬로 수행한다. 결과는 원본 pair 순서대로 병합한다. 대기열 크기를 제한하고 25개 pair마다 checkpoint를 저장한다.

## 실행 요청을 받은 뒤 사용할 명령

새 실행을 만들려면 새 출력 폴더 이름을 사용한다.

```sh
/usr/bin/caffeinate -i sam2/.venv/bin/python linear-transfer/experiments/linear_spatial.py \
  --source linear-transfer/runs/closed-form-full-20261026 \
  --context linear-transfer/runs/linear-context-20261026 \
  --output linear-transfer/runs/linear-spatial-NEW \
  --workers 4
```

기존 중단 지점에서 재개하라는 명시적 요청을 받으면 출력 폴더를 `linear-transfer/runs/linear-spatial-20261027`로 지정한다. `STOPPED.json`은 중단 당시 기록이며, 재개 명령이 이를 자동으로 삭제하지 않는다. 현재 상태는 실행 프로세스·lock과 `results.json`으로 확인한다.

기존 폴더의 `plan.json`에는 코드·입력 hash와 환경이 고정돼 있다. 코드·입력·worker 수·환경이 바뀌면 해당 checkpoint를 그대로 재개하지 말고 새 출력 폴더를 사용한다. 오류를 피하려고 plan이나 hash를 수정하지 않는다.

수치 테스트 명령은 다음과 같다. 데이터셋 실험을 시작하지 않는다.

```sh
sam2/.venv/bin/python -m unittest discover \
  -s linear-transfer/experiments -p 'test_linear_spatial.py' -v
```

## 완료 판단

- LVOS fit/development, MOSE fit/development의 pair·record·공간 관측 수가 원본과 일치해야 한다.
- 새 통계의 center 및 center+mean 부분이 이전 실험 통계와 일치해야 한다.
- 실제 저장 pair의 convolution 출력이 명시적 회귀 행렬 출력과 일치해야 한다.
- `results.json`의 `status`가 `complete`이고 산출물 hash가 맞아야 한다.
- 완료 산출물은 `REPORT.md`, `results.json`, `solutions_fp64.pt`, `models_fp32.pt`, `stats/`다.

일부 충분통계가 존재하는 것만으로 실험 완료나 품질 개선을 보고하지 않는다. 실행 상태와 검증 기록은 run 폴더에 두고 프로젝트 README에는 넣지 않는다.
