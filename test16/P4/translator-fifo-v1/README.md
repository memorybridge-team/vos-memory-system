# Cutie Small → Base FIFO memory Translator, v1
GPU0 전용 작업 디렉터리는 gpu-server의 /workspace/cutie-p3-20261129/translator-fifo-v1 이다. 선행 memory-benefit 작업이 잠금을 해제하고 최종 감사를 마친 뒤 detached 큐가 실행된다. 기존 Cutie·SAM2 코드와 측정 결과는 그대로 사용한다.

## 데이터 및 학습
공식 DAVIS 2017 train 60편을 고정 해시로 학습 48편과 내부 검증 12편으로 분리한다. 스케일과 평균은 학습 영상에서만 계산한다. Small과 Base MEGA를 고정하고, 영상마다 동일한 첫 프레임 RGB와 정답 마스크로 시작해 독립적으로 추론한다. 매 FIFO 쓰기 시점에 같은 버킷·객체·공간 위치의 최신 격자에서 객체당 최대 256개 위치를 추출한다. 두 모델의 예측 마스크는 시간에 따라 달라질 수 있다. 이 차이를 포함한 교사 상태를 학습한다.

토큰별 MLP는 Small의 key와 log-shrinkage로 Base의 두 주소 필드를 예측하고, 같은 위치의 Small 주소와 객체별 value로 Base value를 예측한다. 세 필드에 같은 가중치의 표준화 MSE를 적용한다. 학습 안정성을 위해 변환한 shrinkage를 실제 적용 시 1 이상으로 제한한다. 메타데이터·마스크·sensory·객체 요약은 기존 직접 복사와 같다. 장기 메모리 미사용 FIFO 설정이다.

AdamW, 학습률 0.001, 배치 512, 40 epoch, epoch당 384 step으로 학습한다. 학습 토큰 캐시와 매 epoch 체크포인트를 원자적으로 교체한다. best.pt 선택 기준은 내부 검증 영상별 평균 표준화 오차이다. history.json에 세 필드 각각의 직접 복사 오차와 학습 오차를 남긴다.

## 평가 및 재개
고정한 best.pt로 별도 DAVIS val 30편의 t=5 전환을 평가한다. Small 상태를 Base에 복원한 다음 working memory의 K·shrinkage·V를 모델로 바꾼다. 전환 함수의 입력에 과거 RGB나 Base의 과거 상태가 없다. t+1부터 마지막까지 영상별 J&F, 직접 복사·전체 재생·과거 마스크 재시작의 같은 구간 점수, 첫 출력까지의 지연 및 추가 GPU 할당을 기록한다. val_summary.json이 생성된 뒤 completed를 기록한다. 공식 검증 점수로 체크포인트를 고르지 않는다. LVOS·M3VOS는 첫 학습 실행에 포함하지 않는다.

phase.txt, train.log, history.json, best.pt, latest.pt, val_summary.json이 상태와 산출물이다. 중단 시 같은 디렉터리에서 nohup setsid bash queue.sh </dev/null >>train.log 2>&1 & 로 재개한다.
