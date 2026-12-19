# test26 — Translator 아키텍처 설계 검증 (3방향 × 3시드, 선형층 학습 vs 고정)

리팩토링된 Stitched Translator(`test22` 구조)를 대규모 전체 학습에 투입하기 전에, 3개 방향(**Small → Base+**, **Base+ → Large**, **Small → Large**)에서 3개 구조(`residual_mlp`, `transformer`, `residual_mlp_matched`)와 선형 연결층 고정 여부(`freeze_linear=False` vs `True`)를 3개 시드(seed 0, 1, 2)로 정밀 검증한 실험이다. (2026-11-12, 서버 원본 `/workspace/design-check-20261112/`)

## 실험 설정

- **코드 커밋**: `22eb395` (`COMMIT`)
- **데이터**: MOSEv2 (`fit_cases=160`, `held_cases=40`, `case_seed` 고정)
- **학습**: `updates=2000`, `batch=16`, `lr=3e-4`, `weight_decay=1e-4`, `seeds=[0, 1, 2]`
- **비교 구조**:
  - `ridge` (닫힌 형태 선형 기준선, spatial 4,160 params)
  - `residual_mlp` (선형 연결층 + Pre-LN FFN `mlp_ratio=4`, spatial 37,376 params)
  - `transformer` (선형 연결층 + Pre-LN SR-Attention + FFN, spatial 119,872 params)
  - `residual_mlp_matched` (선형 연결층 + Pre-LN FFN `mlp_ratio=14`, spatial 119,936 params — 파라미터 수 대조군)

## 결과 요약

### 1. 선형 연결층 함께 학습 (`results/results.json`, `freeze_linear=False`)

| 방향 | 모델 | Held-out R² (3시드 평균) | 시드별 R² | norm MSE (`mse/scale`) | Energy Ratio | Std Ratio (med) | Attn/Z | FFN/Z | Corr/Resid | Cos | Stitch Drift |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Small → Base+** | `identity` | −2.4363 | — | — | — | — | — | — | — | — | — |
| (`sp_scale=0.6434`) | `ridge` | 0.7902 | — | 0.1603 | 0.834 | 0.882 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| | `residual_mlp` | 0.8058 | 0.8057, 0.8059, 0.8059 | 0.1484 | 0.857 | 0.898 | 0.000 | 0.337 | 0.579 | 0.568 | 0.012 |
| | `transformer` | 0.8082 | 0.8078, 0.8082, 0.8086 | 0.1465 | 0.859 | 0.901 | 0.130 | 0.361 | 0.595 | 0.581 | 0.012 |
| | **`residual_mlp_matched`** | **0.8100** | 0.8098, 0.8100, 0.8101 | **0.1452** | 0.860 | 0.899 | 0.000 | 0.439 | 0.663 | 0.652 | 0.015 |
| **Base+ → Large** | `identity` | −0.7072 | — | — | — | — | — | — | — | — | — |
| (`sp_scale=2.0744`) | `ridge` | 0.7032 | — | 0.2237 | 0.777 | 0.837 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| | `residual_mlp` | 0.7404 | 0.7403, 0.7402, 0.7406 | 0.1957 | 0.811 | 0.865 | 0.000 | 0.361 | 0.537 | 0.533 | 0.005 |
| | **`transformer`** | **0.7570** | 0.7570, 0.7570, 0.7568 | **0.1832** | **0.825** | **0.876** | 0.295 | 0.393 | 0.585 | 0.579 | 0.005 |
| | `residual_mlp_matched` | 0.7488 | 0.7487, 0.7488, 0.7488 | 0.1894 | 0.819 | 0.871 | 0.000 | 0.452 | 0.613 | 0.605 | 0.005 |
| **Small → Large** | `identity` | −1.0396 | — | — | — | — | — | — | — | — | — |
| (`sp_scale=2.0744`) | `ridge` | 0.6850 | — | 0.2375 | 0.763 | 0.820 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| | `residual_mlp` | 0.7143 | 0.7143, 0.7141, 0.7144 | 0.2154 | 0.789 | 0.847 | 0.000 | 0.355 | 0.507 | 0.505 | 0.008 |
| | **`transformer`** | **0.7244** | 0.7247, 0.7240, 0.7243 | **0.2078** | **0.799** | **0.857** | 0.262 | 0.389 | 0.542 | 0.537 | 0.009 |
| | `residual_mlp_matched` | 0.7216 | 0.7216, 0.7216, 0.7214 | 0.2099 | 0.798 | 0.853 | 0.000 | 0.464 | 0.595 | 0.587 | 0.009 |

### 2. 선형 연결층 고정 (`results_frozen_linear/results.json`, `freeze_linear=True`)

| 방향 | 모델 | Held-out R² (3시드 평균) | norm MSE (`mse/scale`) | Energy Ratio | Std Ratio (med) | Attn/Z | FFN/Z | Stitch Drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small → Base+ | `residual_mlp` / `transformer` / `matched` | 0.8045 / 0.8070 / **0.8081** | 0.1493 / 0.1475 / 0.1466 | 0.856 / 0.861 / 0.860 | 0.897 / 0.901 / 0.901 | 0 / 0.193 / 0 | 0.123 / 0.217 / 0.139 | 0.000 |
| Base+ → Large | `residual_mlp` / **`transformer`** / `matched` | 0.7383 / **0.7543** / 0.7456 | 0.1973 / **0.1852** / 0.1918 | 0.810 / 0.822 / 0.816 | 0.865 / 0.876 / 0.870 | 0 / 0.321 / 0 | 0.188 / 0.328 / 0.208 | 0.000 |
| Small → Large | `residual_mlp` / **`transformer`** / `matched` | 0.7123 / **0.7219** / 0.7186 | 0.2168 / **0.2096** / 0.2121 | 0.789 / 0.799 / 0.796 | 0.848 / 0.856 / 0.853 | 0 / 0.313 / 0 | 0.168 / 0.327 / 0.190 | 0.000 |

- Ridge 기준선 포인터 R²: Small→Base+ **0.5250**, Base+→Large **0.4324**, Small→Large **0.4140**.

## 핵심 결론

1. **Large 타깃(B+→L, S→L)에서는 Spatial Self-Attention이 파라미터 수 이상의 실질적 이득을 준다.** 파라미터를 맞춘 `residual_mlp_matched` 대비 `transformer`가 B+→L에서 R² +0.0082(0.7570 vs 0.7488), S→L에서 +0.0028(0.7244 vs 0.7216) 높고, 3개 시드 편차가 0.0007 이하로 매우 안정적이다.
2. **선형 연결층 고정 여부 영향은 미미하다.** `freeze_linear=True`일 때도 R² 감소는 0.0012~0.0027에 그치며, 비선형 블록이 실제로 Ridge 잔차(`Y − S(X)`)와 높은 정렬도(`cos 0.51~0.65`)로 보정 항을 학습하고 있음을 확인했다.
3. 이 검증을 바탕으로 이후 6방향 전체 학습(`test20`, `test23`)의 표준 아키텍처로 `TransformerStateTranslator` (선형 연결층 학습 허용, Ridge 초기화)가 확정되었다.

## 파일 구성

- `design_check.py`, `design_check_v2.py` — 실험 실행 스크립트
- `results/results.json`, `results/log.txt` — 선형층 학습 허용 전체 결과
- `results_frozen_linear/results.json`, `results_frozen_linear/log.txt` — 선형층 고정 전체 결과
- `smoke/results.json`, `smoke/log.txt` — 사전 스모크 실행 기록
