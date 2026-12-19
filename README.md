### vos-memory-system 저장용

모든 파일은 폴더 형태로 올리고 폴더 안에 README를 작성해주세요

## 최종 보고서 작성용 통합 안내

- [`final-report-data/`](final-report-data/README.md) — **최종 보고서 작성용 전체 실험 데이터북 및 통합 지표 JSON(`master_metrics.json`)**. 2026년 9월~12월 GPU 서버에서 수행한 모든 실험의 타임라인, 정확한 수치, 95% 신뢰구간, 비용, 그림 색인을 한곳에 정리했다.
- [`ieie-split/`](ieie-split/README.md) — **모든 실험의 표준 데이터셋 분할** (전자공학회 논문 3.1절). 학습·검증·시험 영상 목록과 로더.

## 폴더 안내

- [`cmmt-html/`](cmmt-html/README.md) — CMMT의 Small → Base+ 메모리 전달과 상태 조립 과정을 보여 주는 HTML 시각화 자료.
- [`cmmt-evidence/`](cmmt-evidence/nonlinear-v2/README.md) — 초기 비선형 번역기(v2) 아키텍처·리포트·레거시 코드 아카이브.
- [`paired-state-source/`](paired-state-source/2026-10-09/README.md) — Paired state 수집 소스 및 운영 가이드(2026-10-09).
- [`test2/`](test2/README.md) — Small → Base+ 메모리 변환에 전처리와 후처리를 적용하는 실험 코드.
- [`test7/`](test7/README.md) — Base+의 메모리를 다른 Base+ 인스턴스에 복사해 추적 결과가 일치하는지 확인한 실험.
- [`test10/`](test10/README.md) — Small → Base+ 메모리 전달에 아핀 변환을 적용한 실험.
- [`test12/`](test12/README.md) — Base+의 연속 추론과 전체 프레임 재처리(Full Replay)의 출력 및 상태를 비교한 실험.
- [`test14/`](test14/README.md) — Small → Base+ 메모리 변환 모델의 구조를 검토하고 E2E 파인튜닝으로 추적 정확도를 개선한 실험.
- [`test15/`](test15/README.md) — Small → Base+ 전환 시 메모리 재개, 변환, 프롬프트 재시작의 정확도와 비용(지연·GPU 메모리)을 비교한 실험.
- [`test16/`](test16/README.md) — Cutie-small → Cutie-base FIFO/Sensory 메모리 전환 실험(P1~P6, IEIE 분할 보류 평가, 2026-12-01 중단 기록).
- [`test18/`](test18/README.md) — Small → Large 첫 프롬프트 K/V 분리, 첫 프롬프트 재인코딩(`method 1`), 재시작 비교 및 전환 비용 벤치마크(본평가 결과 포함).
- [`test19/`](test19/README.md) — Small → Large 첫 프롬프트 메모리 학습 목표(`c0`, `a1`, `a2`) 비교 및 Cross-Attention 비중 진단(본평가 결과 포함).
- [`test20/`](test20/README.md) — 작은 → 큰 6방향 Transformer·Gemini 학습/J&F 평가, Tiny→Large GT-Dice FT, Large 자체 재주입 검증 및 실패 원인 분석 보고서.
- [`test21/`](test21/README.md) — 선형 변환 연구(Small → Base+, Small → Large, `fcond`, Residual vs Direct MLP)와 192D 영공간 이론·IEIE 분할 실험.
- [`test22/`](test22/README.md) — 리팩토링된 Stitched Transformer Translator 코드·문서 및 Small→Base+ 전체 학습·E2E FT·구조 진단 결과.
- [`test23/`](test23/README.md) — 큰 → 작은 6방향 Transformer Translator 학습과 PUMaVOS·VOST J&F 평가 (표준 IEIE 논문 분할, 2026-12-14).
- [`test24-memory-viz/`](test24-memory-viz/README.md) — Small → Large 메모리를 변환 단계별로 그림으로 비교 (PCA-RGB, 오차 지도, 객체 점수 지도, 잔차, 2026-12-16).
- [`test25-tm-reset/`](test25-tm-reset/README.md) — 추론 중간 시간적 메모리 초기화(Temporal Memory Reset) 절제 실험 (5개 데이터셋 25편 초기 / 69편·84객체 최종, 2026-11-13).
- [`test26-design-check/`](test26-design-check/README.md) — 3방향(S→B+, B+→L, S→L) × 3시드 Translator 아키텍처 설계 검증(선형층 학습 vs 고정, 2026-11-12).
- [`test27-state-collection/`](test27-state-collection/README.md) — SAM 2.1 4모델(Tiny·Small·Base+·Large) 각 26,955 cases(총 107,820개) 공유 Canonical State 구축·검증 기록.
