# test20 — 6방향 학습 비교와 6방향 평가 분석

Tiny, Small, Base+, Large 가운데 **작은 모델 → 큰 모델** 6방향에서 전환 후 J&F를 비교한 실험이다.

- `run_train.sh`, `jf_queue*.sh`: Gemini 설계(`sandbox_copy`, 변경 없음)를 방향별로 학습하고 평가하는 큐
- `jf/`: Gemini, 선형(TF), OLV, Target, Source 비교 (`final_compare.json`, `compare.py`, `gemini_eval.py`)
- `reports/`: Transformer Translator의 6방향 평가와 2026-12-01~02 후속 분석
  - `6방향_평가_절.md`: 6방향 J&F 표(PUMaVOS 50% 전환, M³-VOS 50% 전환)
  - `small-tracking-conditioned-20261201.md`, `translator-failures-20261202.md`, `small-to-large-state-ablation-20261202.md`, `pumavos-vs-m3vos-20261202.md`, `memory-transfer-design-20261202.md`
  - 분석 스크립트: `*.py`, `claude-analysis-scripts/`

## 범위와 한계
- 방향은 작은 → 큰 6개뿐이다. **역방향(큰 → 작은)은 실험하지 않았다.**
- Transformer Translator의 6방향 학습·평가 원본(`six-direction-jf-full`)은 서버 `~/cmmt-six-direction-training/`에 있고 test# 폴더에 들어 있지 않다.
- 학습 결과와 영상별 출력(`runs/`, `jf/data`, 약 200MB)은 서버 `~/vos-memory-system/test20`에 있다.
