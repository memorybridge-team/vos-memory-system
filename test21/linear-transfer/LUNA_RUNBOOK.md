# Luna 실행 지침: 기존 state-pair의 선형 변환

## 목표와 입력

기존 Small·Base+ state-pair에서 OLS/Ridge의 W,b를 계산하고, Small 상태로 Base+ 상태를 얼마나 잘 복원하는지 확인한다. 비교군은 Direct Copy·OLS·Ridge다. 새로운 AdamW 학습, SAM2 상태 생성, VOS 추론은 수행하지 않는다.

OLS/Ridge도 데이터에서 계수를 적합하지만 optimizer·epoch 반복은 사용하지 않는다. 충분통계를 누적한 후 선형 방정식을 푼다. 공간 메모리는 64→64, 포인터는 256→256 affine이며 독립적으로 적합한다.

기존 test10과 같은 prepared state-pair reader·검증 규약을 재사용한다. 실제 전체 입력은 `../state-pairs-runpod-200GB/data/`에 있고, LVOS 목록은 기존 비교 index와 일치한다. `test10/state_pair_examples/`는 예제 pair이므로 전체 입력으로 대체하지 않는다. 기존 학습된 mapper 가중치는 이번 계수 계산에 필요하지 않다.

## 고정 조건

| 항목 | 조건 |
|---|---|
| 데이터 | LVOS 원본 index 전체, MOSE 선택 manifest 전체 |
| 분리 | Dataset별 독립 적합, fit/development 영상 분리 유지 |
| 관측 | 유효 record의 공간 4,096위치와 포인터 1개, padding 제외, occurrence 유지 |
| Alpha | 0, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1 |
| Lambda | alpha × trace(Xc.T @ Xc / N) / d |
| 선택 | Development의 공간·포인터 MSE로 각각 선택, 상대 동률 1e-8이면 작은 alpha |
| OLS cutoff | 정규화 Gram 고유값 상대 cutoff 1e-12 |
| 정밀도 | 누적·solve FP64, export FP32, 공간 handoff BF16 / 포인터 FP32 |
| 실행 | CPU 4 threads, chunk 4,096 rows, 25 pairs마다 checkpoint |

| Dataset | Split | 영상 | Pairs | 유효 records |
|---|---|---:|---:|---:|
| LVOS | fit | 347 | 1,488 | 23,808 |
| LVOS | development | 73 | 315 | 5,040 |
| MOSE | fit | 1,063 | 7,577 | 106,087 |
| MOSE | development | 615 | 3,910 | 55,182 |

MOSE는 선택 manifest 전체이며 공식 전체 데이터셋과 같다고 가정하지 않는다. 공간 관측 수는 records×4,096, 포인터 관측 수는 records다. Development를 fit에 합쳐 재적합하지 않는다. Alpha 0이 선택되면 그대로 보고한다.

## 환경과 시작

기존 SAM2 Python 환경을 고정해서 사용한다. 새 패키지 설치는 필요하지 않다. 아래 환경 지정은 새 shell 호출마다 적용한다. Mac은 전원을 연결하고 덮개를 연 상태로 둔다. `caffeinate -i`는 idle sleep을 억제한다.

```bash
cd '/Users/rokpolar/Documents/종프2/linear-transfer'
LINEAR_TRANSFER_PYTHON='/Users/rokpolar/Documents/종프2/sam2/.venv/bin/python' \
  /usr/bin/caffeinate -i bash run.sh campaign run \
  --directory runs/closed-form-full-20261026 \
  --preflight runs/closed-form-ready-20261026/preflight.json
```

이 명령은 네 단계만 실행한다.

1. `lvos.fit`: 충분통계, OLS/Ridge 계수 계산·선택·export.
2. `lvos.closed_form_evaluation`: Direct/OLS/Ridge 실제 출력 평가.
3. `mose.fit`: 같은 절차로 MOSE 계수 계산.
4. `mose.closed_form_evaluation`: MOSE 복원 오차 평가.

Fit/development × 공간/포인터 × FP64/FP32/handoff 지표를 저장한다. 기존 8단계 AdamW 비교 계획과 이전 preflight는 사용하지 않는다. 준비 검증 기록은 `runs/closed-form-handoff-validation-20261026.json`에 있다. 과거 run은 보존한다.

## 감독과 재개

```bash
LINEAR_TRANSFER_PYTHON='/Users/rokpolar/Documents/종프2/sam2/.venv/bin/python' \
  bash run.sh campaign status --directory runs/closed-form-full-20261026
```

실행 세션을 유지하고 30~60초 이내의 대기로 확인한다. `current_stage`, `progress`의 completed_pairs·records, `stages`의 last_log를 읽는다. 사용자에게 현재 단계와 의미 있는 진척을 간결하게 알린다. 로그 전체나 tensor를 반복 출력하지 않는다.

`updated_at`은 supervisor heartbeat이며 계산 진척 자체는 아니다. 수치가 멈추면 stage log와 정확한 worker PID의 CPU·실행 시간을 확인한다. PID 존재만으로 정상 실행을 판단하지 않는다.

이미 state.json이 있으면 먼저 상태를 읽는다. 살아 있는 작업은 감독만 계속한다. 중단되고 잠금이 해제되었으면 시작 명령 끝에 `--resume`을 추가한다. 완료 단계는 검증 후 건너뛰고 미완료 단계는 마지막 checkpoint부터 재개한다. 마지막 저장 이후 pair는 다시 계산할 수 있지만 최종 집계에 중복하지 않는다.

의도적으로 멈출 때는 실행 terminal에서 Ctrl-C를 한 번 사용한다. 다른 Python 작업을 일괄 종료하지 않는다. `another campaign is running`이면 기존 worker를 확인하고 잠금 파일을 지우지 않는다. Worker는 supervisor가 비정상 종료되어도 잠금을 유지한다.

부분 selection export는 runner가 `selection-interrupted-*`로 보존하고 다시 만든다. 이전 결과·checkpoint를 삭제하거나 hash를 수정하지 않는다.

## 오류 대응

- 단순 중단: 기존 프로세스 종료 후 같은 경로·환경·설정으로 `--resume` 한다.
- 누락 pair, SHA 불일치, split 중복: 실패 경로와 오류를 보고한다. Case 제외나 hash 변경으로 통과시키지 않는다.
- Stale preflight 또는 code/runtime 변경: 변경 원인을 확인한다. 과거 run을 새 코드의 결과와 섞지 않는다. 수정이 필요하면 원인과 수정안을 사용자에게 알린다.
- NaN/Inf, solve·dtype 오류: traceback을 보존한다. 임의 jitter, cutoff·alpha·dtype 변경을 넣지 않는다.
- 메모리·디스크 부족: 실제 사용량을 보고한다. 데이터 삭제나 표본 축소로 임의 해결하지 않는다.
- 승인 실패: 실패한 작업과 사유를 보고하고 승인 경로를 우회하지 않는다.

기존 AdamW checkpoint 비교는 선택적 후속 작업이다. 사용자가 요청하면 구조·원본 index·recipe·선택 epoch·hash를 확인한 파일만 사용한다. 파일이 없거나 조건이 맞지 않으면 그 사실을 보고하며 새 학습으로 대체하지 않는다.

## 완료 기준과 보고

1. `state.json`과 네 단계의 status가 모두 complete다.
2. `plan.json`의 experiment는 `closed_form_state_reconstruction`, scope는 `full_selected_manifest`, methods는 direct/ols/ridge다.
3. 각 평가에 두 split·세 방법·두 성분·세 정밀도가 모두 있고 observations가 고정 입력과 일치한다. MSE가 유한하고 mapper·CSV hash 검증이 통과한다.
4. `summary.md`, `summary.csv`가 있다. Smoke 결과로 전체 실험 결과를 대체하지 않는다.

최종 보고서는 본 실행 폴더의 `FINAL_REPORT.md`에 작성한다. 사용 영상/pair/record 수, 선택 alpha/lambda, development의 Direct/OLS/Ridge MSE·normalized MSE·R²·cosine, Direct 대비 개선, Ridge 효과, 정밀도 영향을 보고한다. 좋지 않은 결과도 그대로 기록한다.

충분통계의 읽기·계산, solve·설정 선택·export 시간과 peak memory를 보고한다. 같은 조건의 AdamW 실행이 없으므로 속도 향상 비율을 주장하지 않는다. 현재 pair의 역사적 source/target 모델 checkpoint hash가 확인되지 않았다는 범위를 명시한다.

Development는 설정 선택에도 사용하므로 독립 test로 부르지 않는다. 상태 복원만으로 실제 VOS 품질, J&F 비열등성, replay 생략 성공을 주장하지 않는다. README에는 진행률·다운로드 상태·검증 이력을 쓰지 않는다.
