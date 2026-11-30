# P3 · GPU0에서 DAVIS 2017 전체와 LVOS·M3VOS 각 20편

서버 경로는 `/workspace/cutie-p3-20261129/expanded/full2017-external20`이다. DAVIS 2017 공식 공개 train 60편과 val 30편을 평가한다. Test-dev와 Test-challenge의 공개 ZIP은 첫 프레임 마스크만 제공한다. 이전 P3와 동일한 480p FIFO, 0-based t=4 및 t=5 전환, 후속 끝 프레임까지 17개 방법을 평가한다. [기존 프로토콜](../README.md) · [DAVIS 공식 배포](https://davischallenge.org/davis2017/code.html)

LVOSv2 valid의 140편 중 첫 프레임에 공식 추적 객체가 모두 있고 RGB와 주석이 모두 대응하는 136편이 표본 후보였다. M3VOS val은 471편 모두 검사를 통과했다. 각 후보를 이름순으로 정렬하고 0과 마지막 위치를 포함하는 20개 등간격 인덱스 `floor(i * (N - 1) / 19)`로 뽑았다. 후보 검사는 프레임·마스크 존재 여부, 첫 주석 및 LVOS 객체 초기화 시점만 읽는다. 영상 ID, 길이, 객체, 누락·제외 이유는 `external.json`에 기록했다. [LVOS 목록](lvos.txt) · [M3VOS 목록](m3vos.txt)

## 실행 및 상태 확인

첫 실행은 2026-11-29 16:58 KST에 시작했다. 서버 작업은 별도 SSH 세션에서 다음과 같이 확인한다. `--print`는 현재 파일을 읽어 즉시 집계한다. `status.json`과 `monitor.tsv`는 서버가 600초마다 기록한다.

```bash
ssh gpu-server
cd /workspace/cutie-p3-20261129/expanded/full2017-external20
python3 code/status.py . --print
tail -n 15 run.log
tail -n 5 monitor.tsv
tail -n 5 logs/davis-assets.log
```

이전 P3의 MEGA 체크포인트와 Cutie 코드·환경을 사용한다. 추론은 인덱스 0이 고정 UUID인지 확인하고 CUDA에 그 GPU만 노출한다. DAVIS ZIP의 HTTP 범위와 크기를 대조하고 조립 후 ZIP CRC를 확인한다. 공개 2017 train/val의 실제 분할 이름 및 모든 RGB·마스크 대응을 검증한 후 평가한다. 서버 프로세스는 SSH나 Codex 연결을 종료해도 실행을 계속한다. 서버 재부팅이나 프로세스 이상 종료 이후에는 아래 명령으로 재개할 수 있다. 완결된 방법은 건너뛰며 실행 잠금이 같은 큐의 중복 실행을 막는다.

```bash
nohup setsid bash code/serve.sh </dev/null >>run.log 2>&1 &
```

`phase.txt`가 `completed`면 260개 영상×컷의 최종 감사를 통과한 상태다. `tables/by_split.csv`에서 분할별 평균을, `tables/per_video.csv`에서 영상·컷별 점수를 본다. [audit.json](tables/audit.json)에는 완료 건수(`completed_cases`), 부분 완료 사례(`partial_cases`), 이전 파일럿 비교(`pilot_replications`)가 기록돼 있다.

### 프레임별 라벨 해시 원자료

GPU 서버의 이 실험 디렉터리 아래 `results/<분할>/<영상>/t<컷>/`에 방법별 원본 JSON이 있다. 동일 모델 복원은 `small.json`과 `restore_small.json`, `base.json`과 `restore_base.json`의 같은 후속 프레임에서 `frames[].label_hash`를 대조한다. Base 전체 재생은 같은 위치의 `base.json`과 `replay.json`을 대조한다. [해시 비교 코드](../summarize.py)

GitHub 보관본의 원본 결과는 분할별 tar.gz에 들어 있다. 각 압축 파일을 이 디렉터리에 풀면 서버와 같은 `results/<분할>/<영상>/t<컷>/` 경로가 만들어진다. [원본 결과 압축 파일](archives/)
