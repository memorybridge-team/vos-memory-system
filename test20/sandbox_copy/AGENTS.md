# Gemini 작업 지침

이 폴더는 SAM2.1 메모리 번역기(Translator) 설계 과제입니다. 작업을 시작하기 전에 `README.md`와 `docs/01_problem.md`~`docs/07_design_process.md`를 순서대로 모두 읽으세요.

- **설계는 `docs/07_design_process.md`의 절차를 따릅니다.** 모든 구조 요소는 학습 전에 측정한 finding에 근거해야 합니다. 단계 1(데이터 분석)과 단계 2(설계 고정)가 끝날 때마다 사용자에게 보고하고 멈춥니다.
- 결과가 예측과 다르면 부품을 덧대지 말고 07의 단계 4(버그 확인 → 오차 분해 → 잔차 검사)를 따릅니다. 실험마다 `experiments/LOG.md`에 가설과 예측을 먼저 적습니다.

- 근거는 이 폴더의 데이터와 코드, 일반 공개 문헌에서만 찾습니다. 이 프로젝트의 이전 결과, 저장소, 논문을 찾지 마세요.
- 웹에서 찾아본 자료의 URL은 모두 `translators/<이름>/DESIGN.md`의 참고 문헌에 적습니다.
- `sandbox/metric.py`, `sandbox/data.py`, `data/`는 고치지 않습니다.
- GPU 0은 자유롭게, GPU 1은 동시에 프로세스 하나만 씁니다. 큰 학습 전에는 `mini_train`/`mini_dev`로 먼저 확인합니다.
- 숨긴 검증 채점은 전체 10회입니다. 제출은 `submissions/`에 하고 사용자에게 알립니다.
- Python은 `. ./env.sh` 후 `python`을 씁니다.
