# test19 · 첫 프롬프트 메모리 학습 목표 비교

SAM 2.1 Small → Large 전환에서 첫 프롬프트 메모리를 더 강하게 학습하면 전환 이후 J&F가 개선되는지 평가한다. 기존 Small → Large Transformer 체크포인트에서 시작해 세 조건을 각각 3 epoch 추가 학습한다.

| 조건 | 학습 목표 |
|---|---|
| `c0` | 기존 상태 손실을 사용하는 대조군 |
| `a1` | 첫 프롬프트 기록이 전체 상태 손실의 절반을 차지하도록 가중 |
| `a2` | 상태 손실에 Large의 메모리 읽기 출력 정합 손실을 추가. 전환 직후 프레임에서 첫 프롬프트 기록만 사용해 번역된 메모리와 Large 원본 메모리의 특징, 마스크 로짓, 객체 점수를 비교 |

PUMaVOS와 M3-VOS의 전환 이후 J&F를 비교한다. 평가 기준과 집계 방식은 [summary.py](summary.py)의 `PROTOCOL`에 있다. 첫 프롬프트와 최근 프레임에 할당되는 메모리 cross-attention 비중은 `attention` 명령으로 진단한다.

## 실행 환경

기존 GPU 서버의 `~/cmmt-six-direction-training` 환경과 체크포인트, SAM 2.1 모델, 데이터셋이 필요하다. GPU 번호 0과 1은 [test19.sh](test19.sh)에 정의된 서버의 GPU UUID에 대응한다. `setup`은 기존 학습·평가 소스를 이 폴더에 복사해 실험에 필요한 변경을 적용한다. 집계에는 기존 6방향 평가 결과를 사용하며, [test18](../test18/)의 프롬프트 비교 결과가 있으면 첫 프롬프트를 Large로 다시 인코딩한 조건과의 격차도 계산한다.

```bash
cd test19
./test19.sh setup
./test19.sh smoke c0 0
./launch.sh
```

`launch.sh`는 평가 프로토콜을 먼저 저장한 뒤 세 조건을 학습하고, 두 데이터셋을 평가해 `runs/summary.json`을 생성한다. 로그는 `logs/`에 저장한다.
