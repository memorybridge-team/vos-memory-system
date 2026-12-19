# test21 — 선형 변환 연구 (Small → Base+, Small → Large)

Translator(비선형)와 비교할 선형 기준선과 선형성의 한계를 다룬 실험 모음이다.

- `linear-transfer/`: 선형 변환 코드와 설정 (`README.md` 참고)
- `runs-summary/`: 실험별 보고서와 요약 JSON만 모았다 (체크포인트·텐서 제외)
  - `linear-summary-20261113.md`: 남길 구조와 버릴 구조를 정리한 한 장 요약
  - `closed-form-slb-20261108`, `sb-linear-vs-nonlinear-20261113`, `small-to-large-check-20261108`, `residual-vs-mlp-20261116`
  - 2026-12-19 보강: `closed-form-slb-20261108/vos/`에 `fcond` 조건부 특징 맵 분석 원자료(`summary_large_*_fcond*.json/.md`, `fcond_*_breakdown.json`) 추가, `residual-vs-mlp-20261116/results/`에 J&F 요약(`puma-summary.json`, `m3-summary.json`)과 학습·빠른 점검 원자료 JSON 추가.
- `theory-192d/`: `out_proj` 256D→64D 병목(192D 영공간)과 Teacher-Forced/Rollout 분리 실험. 이론 문서 3개, 실험 스크립트, 결과(S→B+, S→L)

## 범위와 한계
- 결과가 있는 방향은 **S→B+, S→L**이다. `theory-192d`의 스크립트는 12개 유향 쌍(L→S 포함)을 재도록 짜여 있지만, 결과 파일은 없다.
- 역방향 데이터는 Large→Base+ 선형 R² 0.78(`runs-summary/small-to-large-check-20261108`) 한 건뿐이다.
- 스모크 실행과 중복 검증 로그는 옮기지 않았다. 원본은 로컬 `종프2/linear-transfer/runs/`에 그대로 있다.
