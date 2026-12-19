# gpu-server: SAM2.1 Large state 추출 준비

현재 범위는 Large 모델의 state 추출 준비다. 실제 추출은 아직 실행하지 않았다.

- 작업 위치: `/workspace/cmmt-large-prep-20261103`
- 계획: `data/large-only/plan.json`
- 설정: `configs/large-state-extraction.json`
- 출력 예정: `data/large-only/states/large/<hash 앞 2자리>/<case hash>.pt`
- 대상: 기존 공식 index의 23,358 case(train 22,644 / validation 714). 기존 split을 유지한다.
- 입력 기준: 기존 Small state와 같은 영상·객체·첫 prompt·switch 및 frame/slot/conditioning/validity.
- Tiny state 생성이나 Small state 재저장은 필요하지 않다. 원본 Small 캐시는 정렬 확인에만 읽는다.
- SAM2.1 Large 체크포인트: `/workspace/j700qtcgrg/CMMT/checkpoints/sam2.1_hiera_large.pt`.
- GPU 설정: 물리 GPU 1, RTX 4080 SUPER 32GB. 코드 내부에서는 `CUDA_VISIBLE_DEVICES=1` 적용 뒤 `cuda:0`으로 보인다.
- seed 7, inference BF16 autocast, native state CPU offload, 한 프레임씩 RGB 로딩.
- 각 영상·객체·prompt에 대해 native rollout 한 번에서 여러 switch를 저장한다. 여러 객체를 한꺼번에 추적하는 수집은 아니다.
- 모델별 독립 state `.pt`와 SHA256 sidecar를 저장한다. 결합 pair 파일이나 translator 학습 index를 만들지 않는다.
- 입력과 완료 파일의 체크섬 및 대응 정보를 검사하고, 검증한 완료 파일은 재사용한다. 추출 중간의 predictor 상태를 복원하는 기능은 없다. 해당 영상·객체·prompt의 prefix는 다시 계산할 수 있다.

## 나중에 사용할 명령

```bash
cd /workspace/cmmt-large-prep-20261103
bin/large-state check
```

위 명령은 CPU에서 입력 준비 상태만 검사한다. 아래 명령은 실제 GPU 추출이므로 이번 준비 중에는 실행하지 않았다.

```bash
bin/large-state sample 2
bin/large-state full
```

샘플에서 실제 VRAM·처리량과 state를 확인한 뒤 전체 추출로 진행한다. 준비 단계의 CPU 검사만으로 GPU 추출이 성공했다고 판단하지 않는다.

Large state의 raw tensor 예상량은 약 164 GiB다. 파일 메타데이터와 serialization overhead는 추가된다. 기존 `/workspace/j700qtcgrg` 원본은 유지한다.

## 검증 기록

- `logs/large-only-input-check.json`: 전체 경로·프레임·mask hash·기존 state sidecar 및 대표 원본 tensor 검증.
- `logs/large-only-model-load.json`: CPU에서 Large 모델 구성과 체크포인트 strict load를 검사한 결과. inference는 실행하지 않는다.
- `logs/large-only-cpu-tests.log`: Large 전용 범위 제한과 streaming 전처리·프레임 선택의 CPU fixture 검사.
- `logs/preparation-status.json`: 현재 Large-only 준비 상태. 실제 추출·학습 완료 보고서가 아니다.

기존 두 방향 translator 준비 파일은 `archive/previous-two-direction-preparation/`에 안내와 실행 스크립트를 보관했다. 현재 `bin/stage`는 추출·학습을 실행하지 않고 Large 전용 진입점을 안내한다. 이전 설정 파일은 보존하지만 현재 실행 범위에 포함하지 않는다.
