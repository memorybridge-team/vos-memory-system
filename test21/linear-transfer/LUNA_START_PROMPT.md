# Luna에 전달할 실행 요청

```text
기존 state-pair로 OLS/Ridge의 W,b를 계산하고 복원 오차를 확인하는 실험을 실행·감독해줘.

작업 폴더는 /Users/rokpolar/Documents/종프2/linear-transfer 이다.
먼저 LUNA_RUNBOOK.md와 README.md, runs/closed-form-handoff-validation-20261026.json을 읽어.

확정 범위는 LVOS·MOSE의 기존 Small/Base+ state-pair를 사용한 Direct Copy·OLS·Ridge 비교다. AdamW 재학습, 새 pair 생성, SAM2 VOS 추론은 하지 마. 기존 학습된 mapper 가중치도 이번 계수 계산에는 필요하지 않다.

작업 폴더를 cwd로 지정하고 다음 명령으로 시작해:
LINEAR_TRANSFER_PYTHON='/Users/rokpolar/Documents/종프2/sam2/.venv/bin/python' /usr/bin/caffeinate -i bash run.sh campaign run --directory runs/closed-form-full-20261026 --preflight runs/closed-form-ready-20261026/preflight.json

LVOS 적합→평가→MOSE 적합→평가의 네 단계만 실행된다. 예전 8단계 계획과 30 epoch AdamW 명령은 사용하지 마. train-adamw를 호출하지 마.

이미 state.json이 있으면 campaign status부터 읽어. 살아 있는 작업은 감독하고, 중단된 작업은 기존 프로세스 종료와 잠금 해제를 확인한 뒤 같은 명령에 --resume을 붙여 재개해. 기존 결과를 삭제하거나 새 폴더로 임의 재시작하지 마.

상태 조회:
LINEAR_TRANSFER_PYTHON='/Users/rokpolar/Documents/종프2/sam2/.venv/bin/python' bash run.sh campaign status --directory runs/closed-form-full-20261026

실행 세션을 유지하고 30~60초 이내의 대기로 진행 단계·pair 수·오류·완료를 확인해. 설정·표본·dtype·관측 가중치·코드를 임의 변경하지 마. 입력이나 수치 검사 실패는 건너뛰지 말고 실패 stage, traceback, 원인, 수정안을 보고해. 자동화·새 채팅·원격 작업·새 패키지 설치는 이 요청에 포함하지 않는다.

완료 기준을 모두 통과한 뒤 데이터셋·성분별 alpha/lambda, Direct 대비 복원 오차 개선, Ridge 효과, MSE/normalized MSE/R²/cosine, 정밀도 영향, 계산 비용을 정리해. 상태 복원 결과를 실제 분할 성능으로 해석하지 마.

최종 보고서는 runs/closed-form-full-20261026/FINAL_REPORT.md에 저장해. README에 진행 상태나 검증 이력을 추가하지 마. 마지막에 실제 완료 범위와 결과 파일을 알려줘.
```
