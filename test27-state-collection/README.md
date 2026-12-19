# test27 — 4개 SAM 2.1 모델 공유 Canonical State 수집 및 게시 파이프라인

SAM 2.1의 4개 규모(**Tiny, Small, Base+, Large**)에 대해 5개 VOS 데이터셋의 전환 시점 메모리 상태(`maskmem_features`, `obj_ptr`, 메타데이터)를 동일한 canonical 스키마(`cmmt.model_state.v1`)로 추출·분리·검증해 GPU 서버 공유 저장소(`/workspace/states/`)에 구축한 데이터 엔지니어링 기록이다. (2026-11-03 ~ 2026-11-13)

## 최종 공유 저장소 현황 (`states/state_inventory_counts.json`)

4개 모델 모두 **정확히 26,955 cases**씩, 총 **107,820개의 canonical state 파일**이 동일한 case ID와 정렬(alignment)로 구축 완료되었다.

| 데이터셋 | 공식 split | Tiny | Small | Base+ | Large |
|---|---|---:|---:|---:|---:|
| **MOSEv2** | `train` | 20,841 | 20,841 | 20,841 | 20,841 |
| **MOSEv2** | `validation` | 1,720 | 1,720 | 1,720 | 1,720 |
| **LVOSv2** | `train` | 1,803 | 1,803 | 1,803 | 1,803 |
| **LVOSv2** | `validation` | 714 | 714 | 714 | 714 |
| **M3VOS** | `validation` | 1,589 | 1,589 | 1,589 | 1,589 |
| **VOST** | `validation` | 210 | 210 | 210 | 210 |
| **PUMaVOS** | `validation` | 78 | 78 | 78 | 78 |
| **합계** | — | **26,955** | **26,955** | **26,955** | **26,955** |

## 구축 단계 및 검증 기록

1. **1단계 — Small / Base+ 쌍 분리 (`states/README.md`)**: 기존 26,955 paired cache를 GPU 재추론 없이 CPU에서 모델별 파일로 분리하고, 재독출 후 비트 단위 일치 및 SHA-256 체크섬을 검증했다.
2. **2단계 — Large 상태 사전 준비 (`large-prep/`, 2026-11-03)**:
   - SAM 2.1 Large 체크포인트(224,446,642 params, SHA-256 `2647878d…`, upstream commit `2b90b9f5…`) 및 1차 추출 대상 23,358 cases(3,855 videos; train 22,644 + validation 714, 예상 용량 약 176.1 GB)의 실행 계획과 환경 락(`requirements-lock.txt`)을 고정했다.
3. **3단계 — Large 본추출 및 보충 추출 (`states/large-supplement-publication-complete.json`, 2026-11-06 ~ 11-07)**:
   - 1차 23,358 cases 추출 후, 누락분(외부/보류 평가 분할 등) **3,597 cases** (29.83 GB, `plan_sha256: c14143a0…`)를 보충 추출·검증해 총 **26,955 cases** 게시를 완료했다.
4. **4단계 — Tiny 본추출 (2026-11-13)**:
   - 동일 26,955 cases에 대해 SAM 2.1 Tiny canonical state를 추출·게시하여 4모델 × 3쌍 = **12개 유향 모델 전환 쌍(작은→큰 6방향 + 큰→작은 6방향)** 전체의 학습·평가 기반을 완성했다.

## 후속 실험과의 연결

- **작은 → 큰 6방향 (`test20`)**: 1차 23,358 cases 인덱스(train 22,644 + val 714) 사용. 이후 2026-12-13 감사에서 MOSEv2 test/val 영상 일부가 train에 포함됨을 확인했다.
- **표준 IEIE 분할 (`ieie-split`) & 큰 → 작은 6방향 (`test23`)**: 위 감사를 반영해 MOSEv2 시험 영상 1,110 cases를 완전 제외하고, train 20,541 cases / val 1,707 cases(총 22,248 cases)로 인덱스를 재구성했다.

## 파일 구성

- `states/README.md` — 공유 저장소 구조 및 검증 원칙 문서
- `states/state_inventory_counts.json` — 4모델 × 5데이터셋 실제 `.pt` 파일 수 전수 집계
- `states/large-supplement-publication-complete.json` — Large 보충 3,597건 게시 완료 영수증
- `states/separation-sample-complete.json` — CPU 분리 샘플 검증 영수증
- `large-prep/` — Large 상태 추출 준비 문서(`README.ko.md`), 설정(`configs/*.json`), 체크섬/런타임 점검 로그(`logs/*.json`), 환경 고정 파일(`requirements-lock.txt`, `source-manifest.json`)
