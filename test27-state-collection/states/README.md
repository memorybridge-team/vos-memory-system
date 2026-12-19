# 공유 모델별 state 구조

```text
/workspace/states/
├── small/<dataset>/<official-split>/<case>.pt
├── base_plus/<dataset>/<official-split>/<case>.pt
├── tiny/                       # 예약 경로, 아직 생성하지 않음
├── large/<dataset>/<official-split>/<case>.pt
└── indexes/
    ├── catalog.json            # 원본·모델별 경로·case/alignment 대응
    ├── separation-split-status.json
    ├── separation-split-complete.json
    ├── large-publication-status.json
    └── large-publication-complete.json
```

Dataset 디렉터리는 `MOSEv2`, `LVOSv2`, `VOST`, `PUMaVOS`, `M3VOS`; official split 디렉터리는 `train`, `validation`이다. Fit/development 및 연구용 training role은 폴더명으로 재해석하지 않고 catalog의 원래 case에 보존한다. 기존 Small/Base+ 전체는 26,955 paired caches이며, 현재 Large 추출 대상은 이 중 23,358 cases다. 따라서 모델별 완료 수가 같다고 가정하지 않는다.

Small/Base+는 기존 paired cache를 CPU에서 분리한다. 각 출력의 canonical state tensor를 저장 후 다시 읽어 원본과 bit 단위로 비교하며 checksum과 원본 digest를 보존한다. GPU 재추론은 없다. 두 모델 모두 `cmmt.model_state.v1` envelope 안의 `canonical_state`를 읽는다. Large 역시 같은 envelope 형식이다. 현재 Large 계획에 포함된 case는 동일 `case_id`와 `alignment`를 사용한다. 그 외 case에는 과거 원본 metadata·원본 경로·digest를 보존하며 새로운 alignment를 임의로 만들지 않는다.

**현재 Large 경로는 심볼릭 링크로 제공한다.** 실제 쓰기는 계속 `/workspace/cmmt-large-20261106/states/large/<hash-prefix>/<hash>.pt`에서 이뤄진다. 완료된 `.pt`와 sidecar를 확인하고 SHA-256이 일치하는 파일만 새 구조에 연결한다. 새 표시 파일명에 대응하는 `.sha256`을 생성한다. 이 방식은 진행 중 producer 경로·plan·lock을 바꾸지 않으며 추가 Large tensor 복사 공간이 들지 않는다. 실제 파일을 한 위치로 모으는 이동은 수집 및 최종 검증 종료 후 별도로 할 수 있다. 링크 대상 디렉터리를 삭제하면 안 된다.

CPU 분리와 Large publisher는 `nice -n 10 ionice -c 3`로 실행한다. Full GPU 작업과 독립적이며, 분리 작업은 출력별 검증 재개가 가능하다. 원본 paired cache는 모두 보존한다. 중앙 Small/Base+ 파일 및 완료 Large 파일은 팀원이 읽을 수 있는 0644 권한으로 둔다. Tiny 폴더 생성은 Tiny 추론을 시작한다는 의미가 아니다.

현재 중앙 경로 전체 파일은 분리 및 게시 **진행 중**이다. `*-complete.json`과 기존 GPU 작업의 `/workspace/cmmt-large-20261106/verify.json` 성공을 함께 확인한 뒤 전체 준비 완료로 판단한다.
