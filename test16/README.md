# test16 · Cutie-small → Cutie-base 메모리 전환 실험

영상 객체 분할 도중 Cutie-small에서 Cutie-base로 전환할 때, 과거 RGB를 다시 처리하지 않고 추적을 이어갈 수 있는지 실험했다. 같은 모델은 메모리를 복원해 추론을 재개했다. 다른 모델로 전환할 때는 Small의 메모리를 그대로 복사하면 정확도가 크게 떨어졌고, 메모리 키·shrinkage·객체별 값을 변환하는 학습 모델(Translator v1)이 DAVIS 초반 전환에서 손실의 상당 부분을 회복했다. 이 조건에서 Small을 계속 실행하는 것과 비교한 품질 이득은 확인되지 않았다. [P6 평가](P6/DAVIS_t5_평가.md) · [전체 재점검](점검/Cutie_실험_재점검.md)

## P6 최종 평가

고정된 Translator를 기존 Cutie 전환 실험에서 사용하지 않은 LVOSv2·M3VOS 각 20편에 적용했다. 영상의 25%·50%·75%에서 전환한 120개 조건 모두에서 Translator의 과거 RGB 추가 읽기는 0회였다. 아래 수치는 전환 이후의 영상 균등 평균 J&F다.

| 데이터 | Small 단독 | 직접 복사 | Translator | 첫 프레임·최근 관측 마스크 | Base 전체 재생 |
|---|---:|---:|---:|---:|---:|
| LVOSv2 | 54.23 | 14.32 | 50.36 | 56.04 | 59.24 |
| M3VOS | 60.99 | 7.91 | 62.50 | 62.71 | 66.54 |

직접 복사 대비 개선은 두 표본 모두에서 나타났다. Small 단독 대비 차이는 LVOSv2 −3.87점, M3VOS +1.52점이었고, 영상 단위 95% 구간은 모두 0을 포함했다. [최종 보고서](P6/final/최종_평가.md) · [원자료](P6/final/external_raw/) · [집계·재현 방법](P6/final/프로토콜.md)

## DAVIS에서 직접 복사·변환·재시작 비교

DAVIS 2017 val 30편에서 프레임 0부터 5까지 Small을 실행한 뒤, 프레임 6부터 끝까지 1,819프레임을 채점했다. J&F는 영상별 평균에 같은 가중치를 준 값이다. 시간은 RTX 4080 SUPER 한 대에서 모델과 현재 RGB가 준비된 뒤 첫 출력까지 걸린 시간이다. 영상·방법당 1회 예열하고 3회 측정해 영상 안에서 중앙값을 구한 다음 30편의 중앙값을 취했다.

| 방법 | 전환 후 J&F | 첫 출력까지 |
|---|---:|---:|
| Small 단독 | 89.51 | — |
| Base 단독 | 90.30 | — |
| Small 상태 직접 복사 | 45.67 | 22.89 ms |
| 직전 Small 마스크와 현재 RGB로 재시작 | 86.15 | 8.55 ms |
| 학습한 Translator v1 | 89.60 | 23.13 ms |
| 첫 프레임·최근 관측 마스크와 과거 RGB로 재시작 | 90.54 | 33.96 ms |
| Base로 과거 전체 재생 | 90.30 | 103.48 ms |

Translator − Small 단독은 영상 균등 평균에서 +0.09점이었고, 같은 예측을 추적 객체 61개에 같은 가중치로 집계하면 −0.43점이었다. 위 결과는 FIFO 메모리와 초반 단일 전환 조건에서 얻었다. 중후반 전환은 위 외부 평가에서 다뤘고, 장기 메모리 압축 이후 전환은 미평가 상태다. [프레임별 예측 해시와 점수](P6/raw/d17-val/) · [전환 비용 원자료](P6/timing/) · [집계 기준 점검](점검/Cutie_실험_재점검.md)

## 실험 순서와 자료 위치

| 단계 | 실험 또는 분석 | 결과와 코드 |
|---|---|---|
| P1 | Small/Base 구조·파라미터와 SAM2 메모리 비교. Small 28,747,578개, Base 35,024,186개 | [구조 분석](P1_아키텍처_분석.md) |
| P2 | 지속 상태·객체 ID·쓰기 시계 식별, 추출·주입 명세, CPU 저장소 검사 | [상태 목록](P2_state_inventory.md) · [전송 명세](P2_transfer_spec.md) · [검증 계획](P2_validation_plan.md) · [검사 기록](P2_진행기록.md) |
| P3 파일럿 | DAVIS 두 영상의 동일 모델 복원, Small→Base 직접 복사·상태별 교체·초기화, LT 첫 압축 후 동일 모델 복원 | [복원 대조군](P3/SAME_MODEL_RESULTS.md) · [개입 실험](P3/P3_RESULTS.md) · [스냅샷 구현](P3/handoff.py) |
| P3 1차 확대 | DAVIS 2016/2017 확보분 및 LVOSv2·M3VOS 각 3편에서 t=4·5 전환 | [중복을 반영한 중간 보고서](P3/P3_INTERIM_REPORT_KO.md) · [분할별 평균](P3/expanded/RESULTS.md) · [원본 JSON](P3/expanded/results/) |
| P3 전체 확대 | DAVIS 2017 train 60·val 30편, LVOSv2·M3VOS 각 20편. 130편 × 두 컷 × 17방법 = 4,420개 결과. 직접 복사 34.21, Base 단독 86.76 J&F | [결과](P3/expanded/full2017-external20/RESULTS.md) · [영상·컷별 표](P3/expanded/full2017-external20/tables/per_video.csv) · [원본 JSON 압축](P3/expanded/full2017-external20/archives/) |
| P3 후속 | 직전 마스크로 재시작할 때 학습 없이 Small 메모리를 더하는 효과. 초반·중간·조건부 재등장 컷 417건 × 8방법 = 3,336개 결과 | [결과](P3/followup/RESULTS.md) · [전환 비용](P3/followup/전환_비용_비교.md) · [실행 목록](P3/followup/plan.json) · [원본 JSON 압축](P3/followup/archives/) |
| P4·P5 | FIFO Translator 구현과 학습. DAVIS train을 학습 48·내부 검증 12편으로 분리하고, 40 epoch 중 내부 검증 오차가 가장 낮은 36 epoch 선택 | [학습 보고서](P4/translator-fifo-v1/RESULTS.md) · [구현](P4/translator-fifo-v1/translator.py) · [학습 이력](P4/translator-fifo-v1/history.json) · [추론 가중치](P4/translator-fifo-v1/best.pt) · [학습 재개용](P4/translator-fifo-v1/latest.pt) |
| P6 1차 평가 | 고정 체크포인트로 DAVIS val t=5 품질 재현 및 5개 전환 방식의 지연 450회 측정 | [평가 보고서](P6/DAVIS_t5_평가.md) · [영상별 점수](P6/davis_t5_paired.csv) · [비용 측정 코드](P6/time_davis.py) |
| P6 최종 평가 | DAVIS 630회 타이밍, 외부 40편·120개 전환 조건·7방법 비교 | [최종 평가](P6/final/최종_평가.md) · [영상별 결과](P6/final/external_per_case.csv) |

## 결과를 해석할 때

- 1차 확대의 76개 영상·컷 중 DAVIS 2016·2017 단일 객체 22쌍에서 17개 방법 점수가 모두 같았다. 점수가 다른 다중 객체 8쌍을 유지하고 중복을 한 번씩 세면 54건이다. 동일 모델 라벨 비교 17,208건 중 서로 다른 비교는 14,382건이다. 각 분할 평균은 원래의 분할 전체로 계산했다. [정정이 반영된 기록](P3/expanded/PROGRESS.md)
- P3 M3VOS 표본의 메타데이터 대상은 26개였고 첫 마스크로 초기화·채점한 객체는 25개였다. 한 영상의 ID 2가 9번부터 422번 프레임까지 빠졌다. 또 같은 seed로 새 학습을 시작해도 학습 캐시 유무에 따라 초기 가중치가 달라진다. [영향 범위와 재현 검사](점검/Cutie_실험_재점검.md)
- P3의 Base 주소+값 교체는 별도의 Base 과거 상태를 쓰는 오프라인 진단이다. P3 후속의 K/V 추가는 학습 없는 방법이고 P6 표는 학습된 변환기의 결과다. P3 초기 준비 지연과 P6 첫 출력까지의 지연은 측정 구간이 다르다.

## 원자료 확인과 재현

`test16/`에서 다음 명령으로 파일 무결성과 DAVIS 표를 확인할 수 있다. 집계 스크립트는 저장된 점수와 측정값을 사용하며 Python 표준 라이브러리로 실행된다.

```bash
shasum -a 256 -c MANIFEST.sha256
python3 -B P6/compare_davis.py
python3 -B P6/check_repeats.py
```

P3 대규모 원자료는 데이터 분할당 tar.gz 하나다. 예를 들어 아래 명령을 실행하면 `results/d17-val/<영상>/t<컷>/` 아래에 방법별 JSON이 생성된다. 복원·전체 재생 일치는 이 JSON의 `frames[].label_hash`로 대조할 수 있다. 각 `tables/audit.json`에는 완결 건수·부분 완료 목록·파일럿 재현 기록이 있다.

```bash
cd P3/expanded/full2017-external20
tar -xzf archives/d17-val.tar.gz
```

GPU 실험은 Cutie 커밋 `ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a`, v1.0 MEGA 가중치, PyTorch 2.8.0+cu128과 FP32 설정을 사용했다. 보관한 GPU 러너는 원래 서버의 절대경로와 GPU 선택 설정을 사용한다. 다른 환경에서는 upstream 코드·가중치·데이터셋·Python 모듈 경로와 장치를 맞춰야 한다. 평가에 사용한 DAVIS 지표 코드와 라이선스는 함께 수록했다. [Cutie 원본](https://github.com/hkchengrex/Cutie/tree/ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a) · [원본 가중치 체크섬](P3/approved-assets.sha256) · [지표 코드](P3/metrics/) · [GPU 파일럿 실행법](P3/P3_RESULTS.md) · [학습 설정](P4/translator-fifo-v1/README.md)

보관 범위는 실험 코드, 표본 목록, 결과별 점수·해시, 학습·측정 기록 및 자체 학습한 체크포인트다. 원본 RGB·정답 마스크와 배포처의 Cutie/ResNet 가중치는 각 배포처에서 준비한다. 학습용 중간 토큰 캐시는 DAVIS train에서 학습 스크립트로 생성한다. [학습 스크립트](P4/translator-fifo-v1/train.py) · [파일별 SHA-256](MANIFEST.sha256)
