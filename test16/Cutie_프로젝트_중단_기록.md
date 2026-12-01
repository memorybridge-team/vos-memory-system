# Cutie Small → Base 연구 중단 기록

**일시 중단 · 2026년 12월 1일 (KST)**

Small의 FIFO 상태를 변환해 Base가 과거 RGB를 다시 읽지 않고 추적을 이어가는 경로를 구현했다. 주소·값과 함께 객체별 공간 상태인 sensory를 학습해 넘기면 평가 영상에서 0 초기화보다 전환 손실이 줄었다. Small을 계속 실행할 때보다 전환이 유리한지는 데이터셋에 따라 달랐다. 중단 시점에 Cutie 학습·추론 작업과 관련 사용자 예약 실행을 확인했으며 동작 중인 작업은 없었다. 채팅에서 승인한 설계, 수치 정정, 최종 해석과 파일 위치를 아래에 정리했다. [전체 결과 보고서][results]

## 채팅에서 확정한 결정과 해석

| 단계 | 결정 및 근거 |
|---|---|
| 초기 실험 검증과 기록 정정 | 1차 확대 76개 영상·컷에서 DAVIS 2016/2017 단일 객체 22쌍의 17개 방법 점수가 동일했다. 점수가 다른 다중 객체 8쌍은 유지했다. 중복을 한 번만 센 54건에서 주요 분율은 **35/54, 20/54, 50/54, 49/54**로 정정했다. 17,208개 라벨 비교 중 서로 다른 비교는 **14,382개**였다. 사용자 지시에 따라 추론을 다시 돌리지 않고 분할별 평균 표를 유지했다. 복원·재생 라벨 해시의 인용은 프레임별 결과 JSON으로 연결했다. [P3 정정 기록][p3] |
| DAVIS 학습 변환기와 기준선 | 사용자는 원본 Cutie와 같은 조건에서 비교할 것을 요청했다. DAVIS val 30편의 t=5 조건에서 Small 89.51, Base 90.30, 직접 복사 45.67, 학습 변환 v1 89.60 J&F였다. 같은 조건의 첫 출력은 v1 23.13 ms, Base 전체 재생 103.48 ms였다. 별도의 LVOSv2·M3VOS 외부 20+20편은 DAVIS 학습 v1의 결과다. [DAVIS·외부 평가][p6] |
| 논문 분할과 학습 기간 | 대한전자공학회 논문의 분할에 맞춰 MOSEv2 2,963편과 LVOSv2 420편으로 주소·값 변환기를 두 GPU에서 재학습했다. 40 epoch 이후 이어서 학습해 78 epoch에서 조기 종료했다. 64 epoch의 상태 재구성 점수는 올랐지만, 전체 개발 검증 306편에서 전환 이후 J&F는 40 epoch 대비 MOSEv2 −0.78점, LVOSv2 −0.57점이었다. 최종 전환에는 40 epoch 가중치를 사용했다. 초기 4+4편 파일럿은 점검에 사용했고 최종 비교는 306편 기준으로 판단했다. [추가 학습][continuation] · [전체 비교][dev] |
| sensory 진단과 설계 | MOSEv2 166편에서 sensory만 실제 Base 상태로 교체하자 첫 출력이 **58.08 → 70.37**로 회복됐다. 이 점수는 Base의 과거 상태를 쓰는 원인 진단이다. 실제 전환은 Small의 상태만 입력한다. SAM2 연구에서 obj_ptr를 별도 변환한 접근과 같이, Cutie는 sensory를 별도 1×1 회귀로 학습했다. 주소·값 변환기는 고정하고 직접 복사, 0 초기화, 학습형을 비교했다. MOSEv2 개발 분할의 학습형은 0 초기화보다 첫 출력 +6.81점, 전체 구간 +2.85점이었다. LVOSv2 개발 분할의 전체 구간 차이는 −0.08점이었다. [상태 교체 실험][diagnosis] · [sensory 검증][sensory] |
| 보류 시험과 대조 실험 | 고정 모델로 MOSEv2 내부 보류 183편, PUMaVOS 24편, VOST val 70편을 평가했다. MOSEv2의 영상 ID는 학습·개발과 겹치지 않았으나 **57편**에서 동일 RGB 파일이 나왔다. 전체 183편과 57편을 뺀 126편을 모두 보고했다. 평균 Base 상태와 객체 내 공간 셔플을 대조군에 넣었다. 학습형이 두 조건보다 높은 점수를 얻어 Small sensory의 공간 위치가 추적에 기여한다는 근거를 얻었다. 이 감사는 동일 파일 기준이다. [보류·외부 시험][heldout] · [프레임 중복 감사][rgb-audit] |

## 최종 가중치의 보류·외부 시험

표는 영상 중간 전환 이후 전체 구간의 영상 균등 J&F다. MOSEv2 126편은 학습·개발 영상과 동일한 RGB 파일이 검출되지 않은 부분집합이다. [영상별 결과와 신뢰구간][heldout]

| 범위 | 학습형 전환 | sensory 0 초기화 대비 [95% 구간] | Small 단독 대비 [95% 구간] |
|---|---:|---:|---:|
| MOSEv2 중복 미검출 126편 | 62.32 | +2.68 [+0.44, +5.37] | −1.61 [−3.94, +0.73] |
| PUMaVOS 24편 | 51.01 | +4.91 [+0.86, +10.00] | −11.65 [−19.85, −4.51] |
| VOST val 70편 | 35.96 | +2.97 [+1.35, +4.90] | +1.69 [−0.69, +4.40] |

PUMaVOS에서는 전환 후 Small 대비 10점 이상 하락한 영상이 9/24였다. 최신 모델의 첫 출력 지연 중앙값은 MOSEv2 24.11 ms, PUMaVOS 26.41 ms, VOST 21.05 ms다. 분할별 사전 선정 8편에서 가중치가 올라간 상태로 3회 반복한 측정값이다. [영상별 비용][cost]

## 파일과 재현 자료

| 위치 | 보관 내용 |
|---|---|
| 로컬 `06_연구_확장/` | 실험별 폴더, 한국어 문서, 원본 JSON·로그와 학습 가중치. 입구 문서는 `README.md`다. |
| GPU 서버 `/workspace/cutie-p3-20261129/` | `README.md`에서 가중치·평가 원자료·실행 절차를 찾을 수 있다. 기존 실험 경로를 유지했다. |
| GPU 서버 `archive/` | 학습 캐시와 초기 진단 7,183개 파일을 무손실 압축했다. 원본 SHA-256 검증 후 펼쳐 둔 사본을 삭제해 2.75 GiB를 확보했다. `cleanup-audit.json`에 내역을 남겼고, 재학습 시 `restore.py`로 해당 캐시를 원래 위치에 복원할 수 있다. |
| GitHub `test16/` | 보고서, 추론·학습 코드, 영상별 표, 가중치 및 프레임별 압축 원자료가 있다. `MANIFEST.sha256`으로 게시 파일을 검증할 수 있다. [GitHub 실험 폴더][repo] |

최종 주소·값 가중치는 `P4/translator-fifo-paper-split/best.pt`(40 epoch), sensory 가중치는 `P4/translator-fifo-paper-split/sensory-1x1/sensory.pt`다. [주소·값 가중치][kv] · [sensory 가중치][sensory-weight]

## 미완료 연구 질문

전환할 영상과 시점을 미리 고르는 정책, 장기 메모리 압축 이후 교차 모델 전환, 반복·역방향 전환은 별도 검증이 필요하다. 모델 로딩과 GPU 간 전송을 포함한 서비스 비용도 측정 범위 밖이었다. PUMaVOS의 큰 손실은 Small 단독을 기준선으로 유지할 근거다. 분할 학습 이전의 Cutie 사전학습 노출, 동일 장면의 다른 인코딩은 파일 해시 감사로 판별할 수 없다. [한계 분석][limits]

[repo]: https://github.com/memorybridge-team/vos-memory-system/tree/main/test16
[results]: https://github.com/memorybridge-team/vos-memory-system/blob/abe7165f4afebb0fa395d98e92887c2efa9127a2/test16/Cutie_전체_결과.md
[p3]: https://github.com/memorybridge-team/vos-memory-system/blob/abe7165f4afebb0fa395d98e92887c2efa9127a2/test16/P3/expanded/PROGRESS.md
[p6]: https://github.com/memorybridge-team/vos-memory-system/blob/abe7165f4afebb0fa395d98e92887c2efa9127a2/test16/P6/final/최종_평가.md
[continuation]: https://github.com/memorybridge-team/vos-memory-system/blob/abe7165f4afebb0fa395d98e92887c2efa9127a2/test16/P4/translator-fifo-paper-split/continuation/결과.md
[dev]: https://github.com/memorybridge-team/vos-memory-system/blob/abe7165f4afebb0fa395d98e92887c2efa9127a2/test16/P4/translator-fifo-paper-split/full_validation/결과.md
[diagnosis]: https://github.com/memorybridge-team/vos-memory-system/blob/abe7165f4afebb0fa395d98e92887c2efa9127a2/test16/P4/translator-fifo-paper-split/full_validation/mose_state_diagnosis/결과.md
[sensory]: https://github.com/memorybridge-team/vos-memory-system/blob/abe7165f4afebb0fa395d98e92887c2efa9127a2/test16/P4/translator-fifo-paper-split/sensory-1x1/결과.md
[heldout]: https://github.com/memorybridge-team/vos-memory-system/blob/abe7165f4afebb0fa395d98e92887c2efa9127a2/test16/P4/translator-fifo-paper-split/heldout-fifo/결과.md
[rgb-audit]: https://github.com/memorybridge-team/vos-memory-system/blob/abe7165f4afebb0fa395d98e92887c2efa9127a2/test16/P4/translator-fifo-paper-split/heldout-fifo/all_frame_audit.json
[cost]: https://github.com/memorybridge-team/vos-memory-system/blob/abe7165f4afebb0fa395d98e92887c2efa9127a2/test16/P4/translator-fifo-paper-split/heldout-fifo/cost_per_video.csv
[kv]: https://github.com/memorybridge-team/vos-memory-system/blob/abe7165f4afebb0fa395d98e92887c2efa9127a2/test16/P4/translator-fifo-paper-split/best.pt
[sensory-weight]: https://github.com/memorybridge-team/vos-memory-system/blob/abe7165f4afebb0fa395d98e92887c2efa9127a2/test16/P4/translator-fifo-paper-split/sensory-1x1/sensory.pt
[limits]: https://github.com/memorybridge-team/vos-memory-system/blob/abe7165f4afebb0fa395d98e92887c2efa9127a2/test16/점검/Cutie_전환_연구의_한계.md
