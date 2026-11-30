# P3 데이터셋 확장 중간 결과

GPU 서버에서 공식 480p DAVIS 2016의 확보분 15편, DAVIS 2017의 확보분 17편, LVOSv2 valid 및 M3VOS val 표본 각 3편을 처리했다. DAVIS 두 버전 사이에는 동일 RGB를 쓰는 영상이 있다. 첫 메모리 갱신 직전과 직후인 t=4/5에서 전환하여 마지막 프레임까지 평가했다.

| 데이터 | 평가 편수 | Base | 직접 복사 | 마스크 재시작 | Base 주소+값 교체 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DAVIS 2016 train | 4 / 30 | 93.35 | 28.83 | 93.32 | 93.53 |
| DAVIS 2016 val | 11 / 20 | 90.98 | 56.16 | 90.87 | 90.82 |
| DAVIS 2017 train | 5 / 60 | 92.75 | 36.54 | 92.66 | 92.89 |
| DAVIS 2017 val | 12 / 30 | 91.14 | 61.18 | 91.11 | 91.13 |
| LVOSv2 valid | 3 | 64.23 | 13.48 | 64.13 | 63.47 |
| M3VOS val | 3 | 96.47 | 67.31 | 96.54 | 96.39 |

수치는 전환 이후 J&F의 영상·컷 평균이다. LVOS·M3VOS 표본은 검증 목록을 정렬한 뒤 처음·중간·마지막 영상으로 고정했다. 같은 영상의 두 컷은 후속 구간이 겹치며, DAVIS 2016·2017 단일 객체 22쌍은 같은 영상·컷에서 17개 방법의 점수가 모두 같다. 세 표본을 각 데이터셋 전체로 일반화할 수 없다. LVOS는 기존 P3의 FIFO 및 영상 초반 전환 정책을 사용했다. Base 주소+값 교체는 별도 Base prefix에서 얻은 상태를 쓰는 오프라인 진단이다. 마스크 재시작은 과거 RGB에 접근한다.

전체 76개 영상×컷에서 Small→Small, Base→Base의 추출·주입 직후 상태와 첫 후속 프레임의 내부 및 출력 텐서가 동일했다. 이후 모든 후속 라벨 해시도 일치했다. Base 전체 재생은 매 컷에서 Base 기준과 첫 후속 내부 출력과 후속 라벨 해시가 일치했다. 각 영상·컷의 원본 결과 JSON에서 `frames[].label_hash`를 비교했다(Small과 restore_small, Base와 restore_base·replay). [원본 결과 JSON](results/) · [비교 코드](summarize.py)

이전 DAVIS 파일럿의 공통 방법 J/F 비교 3,570건이 정확히 일치했다. [완결 건수와 파일럿 비교 기록](tables/audit.json) · [재현 방법](README.md)

공식 train/val 전체 평가에는 DAVIS 2017의 나머지 RGB·마스크가 필요하다. DAVIS 2016 공식 마스크를 확보했으며 RGB는 2017 자료에서 재사용할 수 있다. DAVIS 비공개 테스트 분할의 후속 정답은 공개 배포에 포함되지 않는다. [DAVIS 2017 공식 배포](https://davischallenge.org/davis2017/code.html)

[영상별 점수](tables/per_video.csv) · [컷별 평균](tables/by_split.csv) · [진행 기록](PROGRESS.md)
