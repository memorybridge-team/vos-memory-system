# 6. 제출물

## 1) 설계 문서 `translators/<이름>/DESIGN.md`

- **데이터 분석**: 설계 결정의 근거가 된 분석. 예: 모델 간 상관, 채널·위치·기록별 오차 구조, conditioning과 non-conditioning 기록의 차이, 방향별 차이. 분석 코드는 `experiments/<이름>/analysis/`에 둡니다.
- **구조**: 입력, 출력, 각 부분의 역할, 파라미터 수. 기록 하나씩 독립적으로 처리하는지, case의 기록을 함께 보는지 같은 선택과 그 이유.
- **대안 비교**: 검토한 다른 구조와 버린 이유. 가능하면 `mini` split에서 측정한 수치로 보여 주세요.
- **학습 방법**: 손실, 초기화, 최적화, 데이터 샘플링, 6방향을 따로 학습하는지 공유하는지.
- **가설**: state loss의 어떤 부분이 switch 이후 추적 품질에 중요할지, 그리고 이 설계가 그 부분을 어떻게 다루는지.
- **참고 문헌과 검색 기록**: 설계에 쓴 공개 논문과, 웹에서 찾아본 자료의 URL을 모두 적어 주세요.

## 2) 코드 `translators/<이름>/__init__.py`

- `build(direction) -> torch.nn.Module`. 계약은 `sandbox/interface.py`에 있습니다.
- 학습 스크립트나 설정이 `sandbox/train.py`와 다르면 같은 폴더에 넣어 주세요.

## 3) 결과 `experiments/<이름>/`

- 6방향 각각의 학습 로그와 dev state loss(`sandbox.evaluate` 출력 JSON), 같은 방향의 `copy`, `target_mean` 기준선 값.
- 체크포인트(`best.pt`)와 그것을 만든 명령.
- case당 번역 시간, 최대 GPU 메모리, 파라미터 수.

6방향을 다 학습하기 어렵다면 우선 `tiny:large`와 `base_plus:large`부터 해 주세요(간격이 가장 큰 방향과 가장 작은 방향).
