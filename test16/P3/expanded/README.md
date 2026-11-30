# P3 확장 실험 재현

gpu-server의 작업 루트는 `/workspace/cutie-p3-20261129`이다. 원래 P3 코드 및 가중치를 그대로 사용한다. 새 러너, 데이터 목록, 실행 로그 및 결과는 서버에서 `expanded/` 아래에 있다. 이 디렉터리의 코드와 결과표는 연구 워크스페이스 복사본이다.

## 비교 단위

- 동일 영상, 초기 객체, 동일 0-based cut(4 또는 5)의 다음 RGB부터 마지막 RGB까지 추론한다. 각 방법은 자기 예측으로 이후 상태를 갱신한다. LVOS는 배포된 JPG 순서로 처리한다.
- Small/Base only, Base prefix 전체 replay, Original + Last-Visible 마스크 재시작, 직접 복사, 같은 모델로 복원 2종을 실행한다. 6개 Base-native 교체(address, value, 둘의 결합, sensory, summary, 이전 soft mask)와 4개 초기화(value, sensory, summary, 이전 soft mask)도 실행한다. 교체군의 Base prefix와 suffix의 GT는 온라인 직접 복사 방법에 입력되지 않는다.
- DAVIS 2017은 255를 void, DAVIS 2016 원본 이진 마스크는 255를 전경으로 해석한다. 2016과 2017의 영상은 겹칠 수 있다. train과 val을 구분한다. Test-dev/challenge는 공식 배포본에 suffix 정답이 없다.
- 외부 자료에서는 원래 P3와 같은 FIFO, 쓰기 간격 5, 첫 프레임 마스크 규칙을 유지한다. 공식 장기기억 LVOS 벤치마크와는 평가 설정이 다르다. Cutie의 내부 축소로 짧은 변을 480으로 맞추고 출력 확률을 원래 크기로 복원해 채점한다. 두 컷은 장기 영상 *초반*의 전환이다.
- 마스크 재시작은 프레임 0 RGB/마스크와 Small이 각 객체를 마지막으로 보았던 prefix 프레임들의 RGB/예측을 사용한다. 서로 다른 anchor들이면 시간순으로 전체 Small 마스크를 공급한다. 입력 수는 `case.json:last_visible`로 복원 가능하다.
- 원래 P3와 같은 객체별 DAVIS J/F 함수로 채점한다. 각 프레임에서 객체 평균, 영상 내 프레임 평균을 구한다. 분할별로 영상에 동일 가중치를 준다. JF는 0–100이다. `visible_JF`는 정답 전경이 존재하는 객체×프레임만의 별도 평균이다. t4와 t5는 한 영상의 중첩된 suffix다.
- 매 cut에서 같은 모델 추출/주입 직후 모든 상태를 비교한다. 다음 한 프레임에서 decoder logits·readout·출력 텐서의 완전 일치를 검사하고, 이후 모든 라벨 맵의 SHA-256을 기준 모델과 대조한다. Replay도 동일한 첫 출력과 모든 suffix 라벨을 검사한다.
- switch 시각과 GPU 메모리는 메서드별 단일 측정이며 성능 지표는 J/F다. 복원 대조군의 switch 시간에는 내부 동일성 검사도 포함한다. 직접 복사 총시간은 `small_export_ms + switch_ms`이고, oracle의 `switch_ms`는 Base 참조 prefix 생성 비용을 포함하지 않는다.

## 파일과 명령

서버의 이전 P3 트리에서 코드 파일을 `expanded/code/`에 두고 실행한다. 프로세스는 완주한 방법만 원자적으로 기록하므로 같은 환경·데이터·프로토콜에서만 기존 출력 경로로 재개한다. 조건을 바꾸면 새 출력 경로를 사용한다.

```bash
cd /workspace/cutie-p3-20261129
bash expanded/code/launch.sh 0 --dataset d17-val \
  --rgb expanded/local17/JPEGImages/480p --ann expanded/local17/Annotations/480p \
  --list expanded/local17-val.txt
```

로컬의 `expanded/`에서 다음 명령은 완결된 case의 범위·라벨 해시와 과거 pilot J/F를 감사하고 표를 재생성한다.

```bash
python3 summarize.py results tables --pilot ../fifo-cross-ablations
```

각 `results/<dataset>/<video>/t<cut>/case.json`에는 원본 프레임 식별자, 표상 비교, top-30 교집합, 메모리 크기, 타이밍이 있다. 방법별 JSON은 프레임·객체별 J/F와 예측 라벨 해시를 담는다. `tables/audit.json`은 검사 범위, `per_video.csv`와 `by_split.csv`는 각각 영상별 및 분할별 결과다.
