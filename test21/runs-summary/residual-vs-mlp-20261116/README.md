# Residual vs 한 번에 변환(Direct MLP) — Small → Base+ 실험

작성 2026-11-16, 검토 반영 v3. **상태: 검증 단계(전체 preflight, CUDA 1 epoch·재개·evaluate, stage 1 3 seed)와 2차 검토의 완료·재개 보완 2건 완료. 전체 학습은 시작하지 않음. 승인 대기.**

서버 작업 폴더: `gpu-server:/workspace/residual-vs-mlp-20261116/`
로컬 사본(패치·스크립트·설정): 이 폴더의 `code/`

---

## 1. 질문

비슷한 파라미터 수(약 3.7만)와 같은 학습 조건에서, **두 설계 중 어느 쪽이 나은가?** — Residual(`S(M) + FFN(LN(S(M)))`)과 한 번에 변환하는 MLP(`FFN(LN(M))`).

"같은 시작 조건"은 **둘 다 Ridge spatial 초기화를 쓰지 않는다**는 뜻으로만 쓴다. Ridge 초기화 효과는 이 실험의 범위가 아니다.

### 이 비교로 주장할 수 없는 것: skip 연결만의 효과
두 모델은 skip 외에도 다음이 다르다. 그래서 결과는 "두 설계의 비교"이고 "skip 연결의 효과"가 아니다.
- **입력 평균 정보의 경로**: LayerNorm은 위치마다 채널 평균과 크기를 제거한다. Residual은 `S(M)`을 출력에 직접 더하므로 이 정보가 남지만, Direct MLP는 `LN(M)`만 받으므로 그대로 쓸 경로가 없다.
- **stitching layer의 유무**, **hidden 크기**(256 vs 288), **FFN 마지막 층 초기화**(0 vs 기본 init).

skip 자체의 효과를 주장하려면 위 차이를 하나씩 맞춘 별도 통제 실험이 필요하다 (이번 범위 아님).

## 2. 비교 모델

| 이름 | 식 | Spatial 파라미터 | 시작점 |
|---|---|---:|---|
| `residual_random` | `M̂ = S(M) + FFN(LN(S(M)))`, FFN 64→256→64 | 37,376 | S는 `nn.Linear` 기본 init, FFN 마지막 층은 0 (출력 = S(M)에서 출발) |
| `direct_mlp` | `M̂ = FFN(LN(M))`, FFN 64→288→64, skip 없음 | 37,344 | 모두 `nn.Linear` 기본 init |

현재 구조(`residual_mlp`, Ridge 시작)는 비교 대상이 아니고 참고용이다.

### 합의한 공정성 조건 5가지와 구현

| 조건 | 구현 |
|---|---|
| 1. 임의 초기화 | `spatial_init="random"`: stitching layer가 identity 대신 `nn.Linear` 기본 init을 유지. Direct MLP는 stitching layer가 없고, 출력이 FFN뿐이라 마지막 층도 기본 init (0이면 출력이 0) |
| 2. LayerNorm | Direct MLP도 FFN 앞에 `LN`을 둔다: `FFN(LN(M))`. Residual의 `FFN(LN(S(M)))`과 같은 위치 |
| 3. 크기 | hidden 288 (mlp_ratio 4.5)로 37,344 vs 37,376 (차이 32개, 0.09%) |
| 4. 충분한 학습 | 공식 trainer의 early stopping 규칙 (min 15 epoch, 8회 연속 0.2% 미만 개선이면 정지, LR plateau 반감). 상한만 60 → **100 epoch**으로 올림. 100은 수렴 보장이 아니라 상한이다. 정지 사유(`early_stop` / `max_epochs`)를 기록하고, 상한에 닿으면 "미수렴"으로 보고. **정지·LR 감소·best epoch 선택은 spatial 손실만 본다** (`selection_metric="normalized_spatial"`). 고정 pointer 손실은 gradient에는 영향이 없지만, 상대 개선율 0.2% 판정에는 상수로 끼어들기 때문 |
| 5. Pointer 동일 | 두 모델 모두 같은 Ridge pointer 맵을 복사하고 `requires_grad=False`로 고정 (`freeze_pointer=True`) |

그 밖의 학습 조건은 `configs/state_training/residual_mlp.json`과 같다: AdamW lr 3e-4, weight decay 1e-4, global batch 64, microbatch 32, seed 7, 손실 = spatial + pointer 정규화 MSE (pointer는 고정이라 두 모델에서 같은 상수).

## 3. 데이터 — 발견된 문제와 대응

### 원본 paired cache가 삭제되어 있음
- 공식 index(23,358 case, sha `3ae8b00b…`)가 가리키는 `/workspace/j700qtcgrg/CMMT-task07-artifacts/production/*/cache/*/*.pt`가 **전부 없다** (`.pt` 0개, `.prepare.json`만 남음). 폴더 수정 시각 2026-11-13 17:16.
- 같은 시기(11-13 16:48)에 이전 실행들이 쓰던 Python 환경 `/workspace/cmmt-large-prep-20261103/env/`도 사라졌다.
- 확인된 것은 **파일이 없다는 사실**뿐이다. 폴더 수정 시각만으로는 삭제 시각·주체·원인을 알 수 없으며 확정하지 않는다.

### 대응: `/workspace/states`의 분리본으로 같은 데이터를 재구성
- 팀원 catalog(`/workspace/states/indexes/catalog.json`, 26,955 행)는 원본 paired cache를 Small 파일과 Base+ 파일로 **무손실 분리**한 것이다(README: 저장 후 다시 읽어 bit 단위로 비교).
- 분리 파일마다 `provenance`에 원본 경로, **원본 파일의 SHA-256**, 원본 metadata가 들어 있다.
- 로더 패치(`code/data.patch`): 원본 파일이 없으면 catalog에서 두 분리 파일을 찾아 pair를 재구성한다. 재구성 시 확인하는 것:
  1. 각 분리 파일의 bytes가 자기 `.sha256`과 일치
  2. 두 파일의 `original_sha256`이 **공식 index의 sha256과 일치** (같은 원본에서 왔다는 기록이 일치)
  3. 두 파일의 원본 metadata가 서로 같음
  4. 그 뒤로는 원래 `load_pair`의 검사를 그대로 통과해야 함 (validity, case identity, switch frame, dtype, 모델 방향 등)
- 위 2번은 **출처 기록의 일치 검사**다. 분리 파일 안에 적힌 원본 해시가 index와 같다는 뜻이지, 재구성된 텐서가 원본과 같다는 독립적인 증명은 아니다. 원본이 없어 직접 대조는 불가능하다.
- 분리 당시 검증: catalog README는 "저장 후 다시 읽어 bit 단위 비교"라고 적고 있고, `separation.log`에는 26,955 pair 전부 분리 완료가 기록되어 있다. 다만 `separation-split-complete.json`과 status 파일은 소유자(kyudo) 전용 권한이라 읽지 못했고, 분리 스크립트도 찾지 못했다.
- 그래서 **삭제 전에 저장된 통계와 대조**하는 독립 검사를 따로 했다 (6.1–6.2절):
  - 전체 preflight의 정규화 통계(train role 전체 Base+ 텐서의 제곱합·개수)를 이전 실행의 preflight와 비교
  - 재구성 데이터에서 Ridge를 `evaluate`하여 이전 `ridge-state.json`(validation 전체의 spatial/pointer MSE)과 비교
- index 파일과 Ridge(`ridge.pth`, 기존 transformer 실행의 것을 복사)는 그대로다. catalog와 분리 파일의 해시는 보존한다 (6.3절).
- 확인: 30 case 샘플 preflight 통과, missing 0. stage 1 하네스의 Ridge 수치가 이전 design-check와 정확히 같음 (error 0.1603, R² 0.7902).

## 4. 실행 환경

- 이전 환경(torch 2.11)이 없어서 **시스템 Python 3.12 + 공식 venv의 torch 2.8.0+cu128**을 쓴다. `env28.sh`가 이미 쓰던 방식이다.
- SAM2 평가에 필요한 hydra/omegaconf/iopath/antlr4/portalocker/yaml/tqdm은 `/workspace/j700qtcgrg/test10-affine-comparison/eval-deps`에서 `pylibs/`로 심볼릭 링크.
- 환경 파일: `code/env.sh`.

### J&F 재현성 확인 결과 (중요)
torch 2.8에서 PUMaVOS 2개 비디오(chair, eye_area)를 Ridge로 다시 평가해 기존(torch 2.11) 점수와 비교했다.
- small / base / ridge 대부분은 ±0.001 이내로 일치.
- **eye_area 25%의 ridge만 0.285 → 0.424로 크게 달라짐** (collapse 직전 case).
- 이 차이의 원인을 torch 버전으로 확정하지 않는다. PyTorch는 버전·플랫폼 간 같은 결과를 보장하지 않으며, 같은 환경 안에서의 반복 재현성부터 확인해야 한다 (6.4절).
- 결론: **비교 모델과 기준선(ridge / Small / Base+)은 모두 고정된 같은 환경·평가 설정에서 다시 측정**한다. 기존 Transformer(tf) 점수는 별도 참고로만 둔다.

## 5. 코드 변경 (실험 사본에만, push된 브랜치는 건드리지 않음)

서버 `source/`는 기존 학습에 쓴 코드(`/workspace/translator-refactor-20261112/source`, 커밋 9d9a6b8)의 사본이다.

| 파일 | 변경 | 패치 |
|---|---|---|
| `models/_stitched.py` | `TranslatorConfig`에 `structure`("residual"/"direct"), `spatial_init`("ridge"/"random"), `freeze_pointer` 추가. 기본값이 현재 구조와 같아서 기존 동작은 그대로. Direct면 stitching layer를 만들지 않고 block에서 skip을 뺌. `initialize_from_ridge`는 random일 때 pointer만 복사. 예전 payload는 새 필드 없이도 로드 | `code/stitched.patch` |
| `state_training/data.py` | 분리 cache fallback (3절) | `code/data.patch` |
| `state_training/preflight.py` | 파일 존재 확인을 `cache_available()`로 | `code/preflight.patch` |
| `state_training/smoke.py` | 같은 존재 확인 교체 | `code/smoke.patch` |
| `state_training/trainer.py` | ① 정지·LR·best 선택 지표를 `config.selection_metric`으로 ② epoch 루프가 **정상 종료했을 때만** `COMPLETE.json` 작성 (정지 사유, 완료 epoch, 선택 epoch) | `code/trainer.patch` |
| `state_training/policy.py` | `TrainConfig.selection_metric` 추가 (`state_loss` 기본, `normalized_spatial`) | `code/policy.patch` |
| `configs/state_training/residual_random.json`, `direct_mlp.json` | 2절 설정, 상한 100 epoch, `selection_metric="normalized_spatial"`. `_e1`/`_e2`는 같은 설정에 상한만 1/2 (검증용) | `code/*.json` |
| `pipeline.sh` | 완료 판정 재작성 (아래) | `code/pipeline.sh` |
| J&F `jf/code/jf_eval.py` | 방법 `res`, `mlp` 추가 (`RES_PATH`, `MLP_PATH`에서 로드) | `code/patch_jf.py` |

테스트: 저장소 테스트 198 pass, 5 skip. 1개 실패는 config 파일 목록을 세는 테스트로, 새 config 파일과 macOS `._*` 파일 때문이다 (모델 동작과 무관).

### 완료 판정 버그 수정 (검토 1번)
이전 `pipeline.sh`는 trainer가 **매 epoch** 저장하는 `paired_translators.pt`·`training_report.json`이 있으면 학습 완료로 보고, 평가 실패와 관계없이 `DONE`을 만들었다. 수정 후:
- **preflight**: 종료 코드 0이고 보고서의 `launch_ready`·`full_data_ready`가 true일 때만 통과.
- **train**: `train/COMPLETE.json`(정지 사유 `early_stop`/`max_epochs`)이 있고 `training_report.json`의 선택 epoch·마지막 epoch와 일치할 때만 완료. 아니면 `last.ckpt`로 재개 (최대 5회).
- **evaluate**: 종료 코드 0이고 `state.json`의 `artifact_sha256`이 현재 `paired_translators.pt`의 해시와 같고, 지표가 유한할 때만 통과.
- `DONE`은 모든 단계 통과 후에만 생기고, 실패하면 `FAILED`에 사유를 쓰고 종료 코드 1.

모의 실행(`code/mock-test/stub.sh`, 가짜 CLI)으로 확인한 결과:

| 시나리오 | 종료 코드 | DONE | FAILED | 호출 순서 |
|---|---:|---|---|---|
| 학습이 매번 종료 코드 9 | 1 | 없음 | training did not complete | preflight, train, train(resume)×4 |
| 1회 실패 후 재개 성공, 평가 종료 코드 8 | 1 | 없음 | evaluate exit 8 | preflight, train, train(resume), evaluate |
| preflight 보고서 not ready | 1 | 없음 | preflight report not launch_ready | preflight |
| preflight 종료 코드 2 | 1 | 없음 | preflight exit 2 | preflight |
| 1회 실패 후 성공 | 0 | 있음 | — | preflight, train, train(resume), evaluate |
| 완료된 run 재실행 | 0 | 있음 | — | (호출 없음, 모두 건너뜀) |

### 완료·재개 보완 (2차 검토 1·2번)
**1. 이전 완료 기록을 현재 설정과 대조.** 성공 판정을 `code/rvm_checks.py`(`ready`/`complete`/`evaluated`)로 옮겼다. `complete`는 아래를 모두 만족할 때만 통과한다.
- `COMPLETE.json`과 `training_report.json`의 학습 identity(학습 설정 `config.logical()`, 모델 이름, 모델 옵션)가 **지금 요청한 설정 파일**에서 계산한 값과 같다.
- `COMPLETE.json`의 signature가 보고서와 같고, 기록된 모델 해시가 현재 `paired_translators.pt`와 같다.
- 정지 사유가 `early_stop`이거나, `max_epochs`라면 완료 epoch가 **현재 상한 이상**이다.

그래서 상한 2로 끝난 기록은 상한 100 요청에서 미완료로 보고 `last.ckpt`에서 이어서 학습한다. 다른 설정(예: `direct_mlp`)으로 요청하면 미완료로 보고 재개를 시도하지만 trainer가 identity 불일치로 거부하므로 5회 후 `FAILED`로 끝난다. 수동 파일 이동은 더 필요 없다. 실패 이유는 `pipeline.log`에 항목별로 남는다.

**2. 마지막 체크포인트 저장 직후 중단 시 복구.** trainer 패치:
- 재개한 checkpoint가 이미 상한에 도달했거나 early stopping된 상태면, 거부하지 않고 **추가 학습 없이** 그 checkpoint에서 `best.ckpt`(해당 시)·`paired_translators.pt`·`training_report.json`을 다시 쓰고 `COMPLETE.json`(`recovered_from_final_checkpoint: true`)을 쓴다.
- 한 epoch의 저장 순서는 `last.ckpt` → `best.ckpt` → `paired_translators.pt` → `training_report.json` → (루프 종료 후) `COMPLETE.json`. 저장 코드를 `_publish()` 하나로 묶어 복구 경로와 공유한다.
- 이전 `COMPLETE.json`은 재개 identity 검사를 통과한 뒤에만 지운다. 설정이 다른 요청이 들어와도 기존 run의 완료 기록은 남는다.
- `COMPLETE.json`에 signature, identity(설정·모델·옵션), 모델 파일 해시를 추가했다.

**모의 실행** (`code/mock-test/run.sh <빈 폴더>`; 가짜 trainer가 실제 trainer의 재개 규칙을 따름):

| 시나리오 | 종료 코드 | DONE | 호출 | 결과 COMPLETE |
|---|---:|---|---|---|
| 학습 1회 실패 후 성공 | 0 | 있음 | preflight, train, train, evaluate | 2 epoch, max_epochs |
| 학습 매번 실패 | 1 | 없음 | preflight, train×5 | 없음 |
| 상한 2 완료 기록, 상한 100 요청 | 0 | 있음 | train(resume), evaluate | 100 epoch, max_epochs |
| residual 완료 기록, `direct_mlp` 요청 | 1 | 없음 | train(resume)×5 (모두 거부) | 기존 residual 기록 유지 |
| 같은 설정 재실행 | 0 | 있음 | 없음 | 그대로 |
| 마지막 checkpoint 직후 중단 (상한) | 0 | 있음 | preflight, train, train(resume), evaluate | recovered, 모델 파일 최신 epoch로 복구 |
| 마지막 checkpoint 직후 중단 (early stop) | 0 | 있음 | preflight, train, train(resume), evaluate | 20 epoch, early_stop, recovered |

**실제 trainer로 복구 확인 (GPU 0, 1분).** residual epoch 2 run의 `last.ckpt`·`best.ckpt`만 복사하고 `COMPLETE.json`을 없앴으며 `paired_translators.pt`·`training_report.json`을 손상시킨 뒤, 상한 2 설정으로 pipeline을 돌렸다.
- trainer는 7초 만에 학습 없이 종료 코드 0으로 끝났고 `COMPLETE.json`에 `recovered_from_final_checkpoint: true`가 기록됐다.
- 복구된 모델의 텐서와 선택 정보가 원본과 모두 같고, `training_report.json`의 모든 항목이 원본과 같다. 파일 해시는 직렬화 차이로 다르다.
- evaluate 결과(record 수, normalized spatial, state loss)가 원본 `state.json`과 같다.
- early stopping 상태에서의 복구는 같은 코드 경로지만 실제 trainer로는 모의 실행만 했다.
- 실제 run에서 `complete` 검사: 기존 epoch 2 기록(새 항목 없음)은 어떤 설정으로 요청해도 미완료로 판정된다. 따라서 전체 학습 실행 시 epoch 2 checkpoint에서 이어서 학습한다.
- 테스트 폴더는 `runs/recover_test`에 남아 있다 (전체 학습 전에 archive로 옮김).

## 6. 검증 결과 (2026-11-16, 검토 후 수행)

### 6.1 전체 preflight — 통과
- 두 설정 모두 종료 코드 0, `launch_ready`·`full_data_ready` true, **23,358 case / 335,281 record 전부 확인, missing 0, invalid 0** (CPU, 14분).
- **정규화 통계가 삭제 전 실행(`translator-refactor-20261112/runs/sb-tf/preflight-data.json`)과 bit 단위로 같다**: train role 전체 Base+ spatial 제곱합 `54907719977.56645` (84,897,169,408개), pointer `33300429.219165612` (82,907,392개). `data_identity`도 동일.

### 6.2 Ridge 재평가 — 이전 값과 일치
- 재구성 데이터의 validation role에서 Ridge를 `evaluate` → 이전 `ridge-state.json`과 비교.
- **모든 record 그룹(all/present/absent/conditioning/nonconditioning/spatial_used/unused)의 record 수, spatial MSE, pointer MSE가 표기된 모든 자리까지 같다** (all: 11,424 records, spatial 0.10839456403484511, pointer 0.1423077513244905). 정규화된 값만 1e-15 수준의 반올림 차이.
- 이것은 source(Small)와 target(Base+) 텐서가 validation 전체에서 원본과 같은 값을 준다는 독립 검사다. train role은 6.1의 target 통계로 확인했다. train role의 source 텐서를 직접 대조한 값은 없다.

### 6.3 데이터 해시 보존
- `runs/data-hashes.txt`: `catalog.json` `d6f48a90…`, `ridge.pth` `a2beb554…`, `split-file-hashes.json` `e200dad0…`.
- `runs/split-file-hashes.json`: index의 23,358 case 각각에 대해 원본 SHA-256, Small·Base+ 분리 파일 경로와 SHA-256.

### 6.4 J&F 재현성 (같은 환경 반복)
- eye_area를 현재 환경에서 3번 평가: **3번 모두 bit 단위로 같다** (25%: small 0.808544, base 0.464297, ridge 0.423623).
- 따라서 이전 값(0.284753)과의 차이는 같은 환경 안의 실행 간 변동이 아니라 **이전 실행과 지금 실행의 환경 차이**에서 온다. torch 버전은 바뀐 것 중 하나지만, 원인을 그것으로 특정하지는 않는다.

### 6.5 공식 CUDA trainer 1 epoch → 재개 → evaluate — 통과
두 모델 동시 실행 (GPU 0: residual, GPU 1: direct), world size 1.

| | epoch 1 | 재개 후 epoch 2 | evaluate (epoch 2 선택) |
|---|---:|---:|---:|
| residual_random val spatial | 0.16187 | 0.15647 | 0.15647 |
| direct_mlp val spatial | 0.16097 | 0.15742 | 0.15742 |
| (참고) Ridge val spatial | 0.16760 | | |

- epoch당 **676–684초** (약 11분), 두 모델 같음. GPU 사용률은 6–12%로 데이터 로딩이 병목이다.
- `_e1` 설정으로 1 epoch → `COMPLETE.json` (`max_epochs`) → evaluate → `DONE`. 그 뒤 `COMPLETE.json`을 `COMPLETE-e1.json`으로 옮기고 `_e2` 설정으로 실행 → `last.ckpt`에서 재개 (step 5061 → 10122, history 연속) → 다시 `COMPLETE.json`, evaluate, `DONE`.
- evaluate 값이 trainer의 validation 값과 같다.
- 학습 후 pointer 가중치가 Ridge와 **bit 단위로 같다** (고정 확인). 두 모델의 pointer 손실은 0.3543으로 같다.
- GPU 오류 로그 없음. 온도 33–38°C (부하가 낮음), throttle 플래그는 idle(0x1)뿐.
- 1–2 epoch 수치는 학습 초기라 **우열 판단에 쓰지 않는다**.

### 6.6 Stage 1 — 3 seed 완료
seed 0·1은 보존하고, 같은 코드(`quick_check.py` sha `20e47e9b…`)·데이터·설정으로 seed 2만 처음부터 실행했다. held-out 오차(낮을수록 좋음):

| 모델 | 2,000 | 8,000 | 12,000 | 16,000 (seed 0 / 1 / 2) | R² |
|---|---:|---:|---:|---:|---:|
| current_ridge (참고) | 0.148 | 0.145 | 0.144 | 0.1440 / 0.1437 / 0.1437 | 0.812 |
| residual_random | 0.159 | 0.149 | 0.148 | **0.1472 / 0.1466 / 0.1466** | 0.808 |
| direct_mlp | 0.158 | 0.151 | 0.149 | **0.1491 / 0.1488 / 0.1488** | 0.805 |

- Ridge만 쓰면 0.1603. Residual이 Direct보다 약 0.0021 (1.4%) 낮고, 모델 안 seed 범위(≤0.0006)보다 크다. 2,000 update에서는 Direct가 약간 낮다가 8,000부터 역전된다.
- 160 case, 16,000 update의 작은 설정이다. 전체 학습 결과를 대신하지 않는다.

## 7. 전체 학습 실행 방법 (승인 후)

현재 `runs/<name>/train`에는 epoch 2까지의 checkpoint가 있다. 같은 checkpoint에서 이어서 학습한다.

```bash
cd /workspace/residual-vs-mlp-20261116
mv runs/recover_test runs/archive/recover-test-20261116
for r in residual_random direct_mlp; do cp runs/$r/train/COMPLETE.json runs/$r/train/COMPLETE-e2.json; cp runs/$r/state.json runs/$r/state-e2.json; done
setsid nohup ./pipeline.sh residual_random 0 residual_random > runs/residual_random/pipeline-full.out 2>&1 < /dev/null &
setsid nohup ./pipeline.sh direct_mlp 1 direct_mlp > runs/direct_mlp/pipeline-full.out 2>&1 < /dev/null &
```

- 상한 100 epoch에 epoch당 약 11분이면 최대 약 19시간. early stopping이 30–60 epoch에서 걸리면 6–11시간.
- 학습 identity는 `max_epochs`를 포함하지 않으므로 `_e2`에서 본 설정으로 재개할 수 있다 (나머지 설정은 동일).
- `cp`는 epoch 2 기록 보존용이다. 남은 epoch 2 `COMPLETE.json`은 `complete` 검사에서 미완료로 판정되고, trainer가 재개를 받아들인 뒤 지운다. `state.json`은 모델 해시가 바뀌므로 다시 평가된다.
- 실행 중 GPU 1의 온도·throttle·오류 로그를 주기적으로 확인한다.
- 그 뒤 J&F (Stage 3): `code/jf_run.sh GPU SHARD SHARDS DATASET TAG`. 방법 `res`, `mlp`, `ridgenew`. Small/Base+는 evaluator가 같은 실행에서 함께 잰다. PUMaVOS 78 case (26 object × 25/50/75%), M3-VOS 110 case @ 50%. 보고: video 단위 bootstrap paired difference (res − mlp, 각각 − ridge), 95% CI, case별 승/패, collapse 수.

### 해석의 한계
- 전체 학습은 seed 1개다. 첫 비교로는 충분하지만, 작은 데이터의 3 seed가 전체 학습의 seed 검증을 대신하지는 않는다. 최종 우열을 주장하려면 전체 학습도 여러 seed로 확인해야 한다.
- 결과는 "두 설계의 비교"이며 skip 연결만의 효과가 아니다 (1절).

## 8. 검토 항목 처리

| 검토 항목 | 처리 |
|---|---|
| 1. 분리본 재구성 | 전체 23,358 case preflight 통과, 정규화 통계 bit 일치, validation Ridge MSE 일치 (6.1–6.2). 해시 보존 (6.3) |
| 2. torch 2.8 | 모든 비교 모델과 기준선을 같은 환경·평가 설정에서 다시 측정한다. 같은 환경 반복은 bit 단위 재현 (6.4) |
| 3. 100 epoch·GPU 동시 | 100은 상한. 정지 사유 기록. GPU 1의 온도·throttle·오류를 실행 중 확인 |
| 4. Stage 1 | seed 2만 추가 실행 (6.6) |
| 5. 팀 공유 | 아래 초안. 보내지 않았다 |
| 완료 판정 버그 | 수정 및 모의 실행 확인 (5절) |
| skip 효과 분리 불가 | 1절에 범위 명시 |
| 정지 기준 | spatial 손실로 통일 (2절, 5절) |
| 2차 1. 완료 기록과 현재 설정 대조 | `rvm_checks.py complete`, 모의 실행 (5절) |
| 2차 2. 마지막 checkpoint 직후 중단 | trainer가 최종 checkpoint를 추가 학습 없이 마무리. 모의 실행과 실제 trainer로 확인 (5절) |
| 2차: 통계 일치의 한계 | 유지: 정규화 통계와 Ridge MSE 일치는 원본 텐서 전체의 동일성 증명이 아니다 (3절) |

### 팀 공유 초안 (전송 안 함)
> gpu-server에서 공식 학습 index(`official-20261005T012256KST`)가 가리키는 paired cache `.pt` 파일이 `/workspace/j700qtcgrg/CMMT-task07-artifacts/production/*/cache/` 아래에 하나도 없습니다(`.prepare.json`만 남아 있음). `/workspace/cmmt-large-prep-20261103/env/`도 없습니다. 이 index로 공식 trainer를 돌리면 preflight에서 0 case로 실패합니다. `/workspace/states`의 Small/Base+ 분리본으로 재구성하면 정규화 통계와 validation Ridge MSE가 이전 값과 같게 나옵니다. 의도된 정리였는지 확인 부탁드립니다.

## 9. 아직 검증하지 않은 것
- 전체 학습과 early stopping은 2026-11-16에 끝났다(10절). seed는 1개뿐이다.
- 실제 학습 중단(학습 도중 프로세스 kill)에서의 재개는 시험하지 않았다. 시험한 것은 epoch 경계의 `last.ckpt` 재개다.
- J&F는 seed 1개로만 측정했다(10절).

## 10. 결과 (2026-11-17 완료)

### 10.1 학습 (둘 다 early stop, seed 1개)

| 모델 | 멈춘 epoch | 선택 epoch | val spatial | state loss |
|---|---|---|---|---|
| Residual | 43 | 40 | 0.14559 | 0.4999 |
| Direct MLP | 38 | 35 | 0.14907 | 0.5034 |
| Ridge (참고) | – | – | 0.16760 | – |

Residual이 val spatial 오차가 2.3% 낮다.

### 10.2 J&F (전환 후 구간, 영상 평균 x100, 영상 단위 paired bootstrap 95% CI)

| 데이터 | 범위 | Residual | Direct MLP | Ridge | Res−MLP | MLP−Ridge |
|---|---|---|---|---|---|---|
| PUMaVOS | 26 case / 24 영상, 25·50·75% 합산 | 67.53 | 67.66 | 67.80 | −0.13 [−1.27, +1.06] | −0.14 |
| M3-VOS | 이전 실험과 같은 앞쪽 110 case / 81 영상, 50% | 60.74 | 62.15 | 59.21 | −1.42 [−3.67, +0.45] | +2.94 [+0.84, +5.42] |
| M3-VOS | val 전체 530 case / 471 영상, 50% (최종) | 62.45 | 63.07 | 60.98 | −0.62 [−1.20, −0.09] | +2.09 [+1.23, +3.05] |

- 학습 지표는 Residual이 낫지만 J&F에서는 그 차이가 나타나지 않는다. PUMaVOS에서는 셋이 같고, M3-VOS 전체에서는 Direct MLP가 0.62점 높다(CI가 0을 벗어남, case 승패 55/96). 처음 30프레임 차이(−0.27 [−0.47, −0.08])보다 전환 후 전체 차이가 커서, 오차가 이어지며 벌어지는 모양이다. 붕괴 case(530개 중)는 Residual 38, MLP 32, Ridge 49.
- seed 1개 결과다.
- 이번 M3-VOS 실행은 `--max-videos`를 주지 않아 이전 실험(앞쪽 110 case)과 달리 val 전체를 돌았다. 이전 실험과 비교할 때는 110 case 행을 쓴다. 요약 파일: 서버 `jf/puma-summary.json`, `jf/m3-first110-summary.json`, `jf/m3-summary.json`.
