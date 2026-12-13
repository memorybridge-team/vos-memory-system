# Ridge + Residual FFN 타당성 Ablation 설계 (Small → Base+)

작성 2026-11-16. 실험은 아직 돌리지 않았다. gpu-server는 NetBird 로그인이 필요한 상태라 서버의 `design_check.py`는 이번에 직접 열어 보지 못했고, 아래 내용은 로컬 문서(`vos-memory-translator-nonlinear-refactor/docs/paper_check_report.md` 6절, `training_handover.md`)와 이전 실행 기록에 근거한다.

---

## 0. 이미 있는 결과 — 무엇이 답해졌고 무엇이 비어 있나

### 질문 1. Small과 Base+ 메모리 사이에 충분한 선형 관계가 있는가 → **대부분 답이 나와 있음**

| 근거 | 수치 | 출처 |
|---|---|---|
| 두 모델 메모리 좌표 자체는 무관 | cosine S–B −.01, identity R² −2.44 | `small-to-large-check-20261108`, paper_check_report 6A |
| 1×1 ridge(현재 stitching layer) held-out R² | **0.790** (200 case fit) | paper_check_report 6A |
| 3×3 ridge R² | 0.78 (800 fit, M3-VOS+PUMaVOS test), 1×1은 약 .03–.05 낮음 | `linear_r2.json` |
| fit 크기 민감도 | 200 case로 전체 22,644 case와 R² 차 0.002 이내 | `sb-linear-vs-nonlinear-20261113` |
| 가장 나쁜 채널 ridge R² | 0.68 | paper_check_report 6A |
| pointer ridge R² | 0.525 (MSE 학습으로 개선 안 됨) | paper_check_report 6A |
| **ridge만으로 J&F** | PUMaVOS 50%: ridge 64.03 / tf 64.32 / paper 64.86, M3-VOS: ridge 58.72 / tf 59.70 | `translator-refactor-20261112` |
| conv ridge + 채널 대비 보정(vm) | PUMaVOS 68.98, M3-VOS 62.25 — e2e 미세조정 모델과 동급 | `closed-form-slb-20261108` |

→ "선형 변환이 분산의 약 79%를 설명하고, J&F에서도 ridge 단독이 학습 모델과 1점 안팎 차이"까지는 이미 측정됨. 이번에 새로 필요한 것은 **분석의 정리**(채널별·record 종류별 분해)이지 새 학습이 아니다.

### 질문 2. Ridge 이후 Residual 보정이 Direct MLP보다 유리한가 → **비어 있음**

이미 있는 것:
- Residual FFN이 ridge 잔여 오차의 **7.4%**(S→B+)만 줄임 (2,000 update, 3 seed).
- 공동 학습 시 stitching layer가 ridge에서 표류: 블록을 떼면 stitch 단독 오차가 ridge보다 **37% 나쁨**(0.1603 → 0.2189), 보정 크기가 stitched memory의 34%. ridge에 고정하면 오차 비용 약 1%, 보정 크기 12%.
- 출력 채널 std가 target의 85–90% (대비 부족).

**없는 것** (이번 실험의 대상):
1. Ridge 없이 학습한 모델 (Direct MLP, 또는 같은 구조를 identity 시작으로 학습)
2. `S(M) + F(M)` (입력 residual)
3. "skip 연결 효과"와 "ridge 초기화 효과"의 분리

주의: 논문 Translator(r2, 457k params, 구 구조)는 ridge 시작 없이 학습한 모델이라 일종의 Direct 기준이지만 구조가 달라 깨끗한 비교가 아니다. 참고값으로만 쓴다.

---

## 1. 비교 모델

Pointer는 모든 모델에서 **같은 ridge 선형 맵에 고정**한다 (MSE로는 배울 게 없다는 기존 결과가 있고, 비교를 spatial 경로로 한정하기 위해). FFN 폭과 LayerNorm 위치는 현재 `residual_mlp`와 같다.

| ID | 이름 | 식 | 초기화 | Spatial params |
|---|---|---|---|---:|
| **A** | Ridge Only | `S(M)` | ridge, 학습 없음 | 4,160 |
| **B** | Direct MLP | `F'(LN(M))`, hidden 288 | 기본 init | 37,344 |
| **C** | Ridge + Residual FFN (현재) | `S(M) + F(LN(S(M)))` | S=ridge, fc2=0 | 37,376 |
| **D** | Ridge + Input Residual FFN | `S(M) + F(LN(M))` | S=ridge, fc2=0 | 37,376 |
| **C0** | C, ridge 없이 | `S(M) + F(LN(S(M)))` | S=identity(코드 기본), fc2=0 | 37,376 |
| **E** | Ridge-init MLP, skip 없음 | `F'(LN(S(M)))` | S=ridge, F' 기본 init | 37,376 |
| C-frz (선택) | C, S를 ridge에 고정 | C와 동일 | S 고정 | 33,216 학습 |

- B의 hidden 288은 C와 파라미터 수를 맞추기 위한 값 (129h + 192 ≈ 37,376).
- B와 E는 출력이 skip을 거치지 않으므로 fc2를 0으로 두면 출력이 0에서 시작한다. 기본 init을 쓴다.

### 효과 분리 (2×2 + 1)

|  | ridge 초기화 있음 | ridge 초기화 없음 |
|---|---|---|
| **linear skip 있음** | C | C0 |
| **linear skip 없음** | E | B |

- **ridge 초기화 효과** = C − C0 (skip 있을 때), E − B (skip 없을 때)
- **residual(skip) 구조 효과** = C − E (ridge 있을 때), C0 − B (ridge 없을 때)
- **교호작용**: 두 차이의 차이. "ridge가 skip과 결합할 때만 도움이 되는가"
- **FFN 입력 선택** = D − C (둘 다 ridge 시작이므로 순수하게 F가 무엇을 보는지의 차이)
- **비선형의 몫** = C − A (현재 7.4%를 full 학습에서 다시 측정)
- **표류 효과** = C − C-frz (이미 짧은 학습에서 약 1%; full 학습에서 확인)

---

## 2. 데이터와 학습 조건

- **데이터**: 기존 공식 index(23,358 case, sha `3ae8b00b…`)와 그 train/validation 분할, Small→Base+ paired state cache 그대로. Ridge는 기존 `ridge.pth`(같은 index로 fit) 재사용 — 새로 fit하지 않는다.
- **학습 조건**: 모든 모델이 `configs/state_training/residual_mlp.json`과 동일 — AdamW lr 3e-4, wd 1e-4, global batch 64, seed 7, 같은 early stopping 규칙. 바꾸는 것은 구조와 초기화뿐.
- **공정성 문제 하나**: ridge 없이 시작하는 B, C0는 시작 오차가 훨씬 크다(identity R² −2.44). 짧은 학습에서는 "수렴이 느린 것"과 "도달점이 낮은 것"이 섞인다. 그래서 1단계에서 **학습 곡선**을 남기고, 2단계 full 학습에서는 max_epochs를 모든 모델에 동일하게 두되 best epoch가 상한에 붙으면 그 모델은 "미수렴"으로 표기한다.

---

## 3. 2단계 진행

### 1단계 — State 수준 스크리닝 (싸고 빠름)

기존 `design-check-20261112` 하네스를 그대로 확장한다.
- 200 case(fit 160 / held-out 40, 다른 video), 3 seed, 업데이트 **2,000과 8,000** 두 지점 기록.
- 기존 실행이 3모델 × 3 seed에 약 6분(GPU 0, 0.8 GB)이었으므로, 6모델 × 3 seed × 8,000 update는 GPU 0에서 약 1시간 이내로 예상.
- 측정 지표 (모두 held-out):
  - spatial 오차 / R² (전체, 채널별 최소, **conditioning record vs recent record 분리**)
  - 출력/target 채널 std 비율 (대비)
  - C, D, C0: "stitch only" 오차와 보정 크기/ stitched 비율 (표류 진단, 기존 코드 재사용)
  - 학습 곡선 (매 250 update)

### 2단계 — 공식 trainer full 학습 + J&F

1단계에서 seed 노이즈보다 큰 차이가 난 모델만 올린다. 최소 세트는 **B, C, C0, D** (A는 기존 `ridge.pth`, E는 1단계 결과에 따라).

- 학습: 공식 trainer. 기존 transformer 실행이 2 GPU에서 epoch당 약 5분 50초, epoch 35에서 종료. MLP 계열은 더 가볍겠지만 보수적으로 모델당 2–3.5시간 → 4모델 약 10–14시간. GPU 소음 제약상 학습은 GPU 0 위주로 순차 실행 권장.
- State 평가: `cmmt-state-training evaluate` (validation role). ridge 기준도 같은 명령으로.
- **J&F**: 리뷰 evaluator, 기존 transformer 평가와 같은 case·switch frame.
  - PUMaVOS 78 case @ 25/50/75%, M3-VOS 110 case @ 50%.
  - 방법: small, base, A(ridge), B, C, C0, D (+E). 기존 tf(64.32 / 59.70)와 paper r2는 이미 있는 점수를 join.
  - evaluator 메모리 한계 때문에 프로세스당 3개 방법 이하로 나눠 돌린다 (긴 video에서 5방법 OOM 이력).
  - 보고: video 단위 bootstrap paired difference와 95% CI, case별 승/패, collapse(J&F<10) 수.

e2e 미세조정은 이번 범위에 넣지 않는다. 질문이 "같은 MSE 학습 조건에서 구조와 초기화가 의미 있는가"이기 때문이다. 다만 기존 기록상 e2e 이후에는 구조 차이가 노이즈 수준으로 줄었으므로, 결론에 "MSE 학습 조건에서의 결과"라고 명시한다.

---

## 4. Ridge 설명력 분석 (학습 없이, CPU로 가능)

기존 ridge 산출물과 1단계 하네스 데이터만으로:
1. **분산 분해**: 전체 target 분산 = ridge가 설명(79%) + C가 추가로 설명 + 남은 오차. "비선형으로 더 얻을 수 있는 몫"을 % 로 제시.
2. **채널별 R² 분포**: ridge vs C. 비선형 이득이 특정 채널에 몰리는지.
3. **Record 종류별**: conditioning record vs recent record. 기존 Large 실험에서 J&F 손실이 conditioning record에 집중됐으므로 여기서 R²가 어떤지가 J&F 해석에 직접 연결된다.
4. **1×1 vs 3×3 ridge**: 공간 이웃 정보의 선형 몫 (이미 측정됨: 약 .03–.05). 비선형 FFN 이득(7%)과 같은 단위로 비교.
5. **R² vs J&F 연결**: 모델별 (state R², J&F) 점을 하나의 표로. 기존 기록상 R²는 J&F를 잘 예측하지 못했으므로, 이 표가 "state 지표만으로 구조를 고르면 안 된다"는 주장의 근거가 될 수 있다.

---

## 5. 판정 기준 (미리 정해 둠)

- **State**: 차이가 seed half-range의 3배 이상이면 "state에서 차이 있음".
- **J&F**: paired difference의 95% CI가 0을 포함하지 않으면 "차이 있음". CI가 0을 포함하고 |차이| < 1.0이면 "차이 없음".
- 해석:
  - C ≈ A (J&F) → 현재 구조의 비선형 블록은 MSE 학습에서는 실익이 없음. 설계의 정당성은 "ridge가 대부분"에 있음.
  - C > C0 → ridge 초기화가 필요. C ≈ C0 → 초기화는 수렴 속도만 바꿈 (학습 곡선으로 확인).
  - C > E, C0 > B → linear skip 구조가 유효.
  - C > B 인데 C ≈ C0 ≈ ... → 이득은 skip 구조에서 온 것이지 ridge에서 온 것이 아님.
  - D > C → FFN이 원본 입력을 보는 편이 낫다 (S의 출력이 정보를 잃는다는 뜻). D ≈ C → 현재 구조 유지.

---

## 6. 최소 코드 변경

원칙: 1단계는 실험 스크립트 안에서만 변형을 만든다. `models/`는 2단계에서 공식 trainer와 evaluator가 payload를 읽어야 할 때만 건드린다. 작업 브랜치는 이미 push된 `feat/translator-model-refactor`가 아니라 새 실험 브랜치(예: `exp/ridge-residual-ablation`).

### 1단계 (하네스만)
- `design_check.py`에 모델 생성 분기 추가: B, D, E, C0, C-frz. 각각 10–20줄.
  - C0: `initialize_from_ridge` 호출만 생략.
  - D: forward를 `S(M) + F(LN(M))`로 바꾼 서브클래스.
  - B/E: stitch를 빼거나 skip을 뺀 서브클래스, fc2 기본 init.
  - pointer: 모든 모델에서 ridge 복사 후 `requires_grad_(False)`.
- 학습 곡선 기록 (250 update마다 held-out 오차).

### 2단계 (공식 경로)
1. `TranslatorConfig`에 필드 두 개:
   - `skip: "stitched" | "input" | "none"` (기본 `"stitched"` = 현재)
   - `stitch: bool` (기본 `True`; B만 `False`)
   기본값이 현재 구조와 같아서 기존 payload·테스트는 그대로 동작. `TranslatorBlock.forward`와 `SpatialTranslator.forward`에서 분기, 약 30줄.
2. `registry.py`에 실험 preset 4개 (`group="ablation"`): `ablation_direct_mlp`(mlp_ratio 4.5, stitch False, skip none), `ablation_input_residual`(skip input), `ablation_no_skip`(skip none), C0는 preset이 아니라 trainer 옵션.
3. `trainer.py:133`: `--ridge-init`을 강제하는 검사에 `--allow-identity-start` 플래그 하나 (B, C0 전용). 사용 여부를 run metadata에 기록.
4. pointer 고정: `policy.py`의 param group에서 pointer를 제외하는 옵션 (모든 ablation 모델에 동일 적용).
5. `configs/state_training/ablation_*.json` 4개 (training 블록은 `residual_mlp.json` 복사).
6. 테스트: 각 preset이 payload 저장/로드 왕복, C와 D가 ridge 시작 시점에 출력이 ridge와 동일한지 확인.

evaluator는 `cmmt.stitched_translator.v1` payload를 이미 읽으므로 config 필드만 추가하면 수정이 필요 없다.

---

## 7. 결정이 필요한 것

1. **2단계 학습 예산**: 모든 모델 동일한 early stopping (현재 규칙, 모델당 최대 약 3.5시간)으로 갈지, 시간 절약을 위해 고정 epoch(예: 30)로 갈지.
2. **Pointer 고정 여부**: 위 설계는 모든 모델에서 ridge 고정. 현재 공식 학습은 pointer도 같이 학습한다 (MSE로는 변하지 않는다는 기록이 있어 결과 차이는 작을 것).
3. **E(ridge-init MLP, skip 없음) 포함 여부**: 2×2를 채우려면 필요하지만 J&F까지 올릴지는 1단계 결과로 결정해도 된다.

## 참고 위치

- 하네스와 기존 진단 결과: gpu-server `/workspace/design-check-20261112/` (`design_check.py`, `design_check_v2.py`, `results/`, `results_frozen_linear/`)
- 기존 transformer 학습과 J&F: gpu-server `/workspace/translator-refactor-20261112/` (`ridge.pth`, `jf/`)
- 모델 코드: `vos-memory-translator-nonlinear-refactor/src/vos_memory_inspector/models/_stitched.py`
- 기존 진단 보고: `vos-memory-translator-nonlinear-refactor/docs/paper_check_report.md` 6절
