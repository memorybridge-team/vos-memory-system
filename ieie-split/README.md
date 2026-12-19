# ieie-split — 표준 데이터셋 분할

대한전자공학회 제출 논문 3.1절의 학습·검증·시험 분할을 한 파일로 고정했다. **모든 실험은 방향(작은→큰, 큰→작은)과 관계없이 이 분할을 쓴다.** 논문 PDF나 예전 스크립트에서 분할을 다시 만들지 않는다.

| 역할 | MOSEv2 | LVOSv2 | PUMaVOS | VOST | 용도 |
|---|---:|---:|---:|---:|---|
| train | 2,963 | 420 | — | — | 변환기 학습, 정규화 통계 |
| validation | 166 | 140 | — | — | 체크포인트·하이퍼파라미터 선택 |
| test | 183 (내부 시험) | — | 24 (전체) | 70 (공식 val) | 최종 보고만. 학습·선택에 쓰지 않는다 |

- MOSEv2는 공식 train을 seed 7로 3,300 / 183 / 183으로 나눈 분할(`mosev2_90_05_05_v1`, SHA-256 `9899ed2b…`)에서 논문 인덱스에 사례가 있는 영상만 쓴다. 나머지 354편(`mose_unused`)은 어떤 역할로도 쓰지 않는다.
- LVOSv2는 공식 train / valid를 그대로 쓴다.
- M3-VOS는 논문 분할에 없다. 쓰면 "논문 분할 외 추가 평가"로 따로 표시한다.
- `cases`에 영상별 프롬프트 프레임과 전환 프레임(train/validation은 논문 인덱스, test는 보류 프로토콜의 컷)이 들어 있다.

## 사용법

폴더를 통째로 서버에 복사한 뒤:

```python
import sys; sys.path.insert(0, "/path/to/ieie-split")
from ieie_split import load_split

split = load_split()                       # 파일이 바뀌면 SHA-256 검사에서 멈춘다
train = split.videos("train", "MOSEv2")
root = split.root("train", "MOSEv2")       # 서버 데이터 경로
split.check(my_train_ids, role="train", dataset="MOSEv2")  # 다른 역할 영상이 섞이면 오류
```

## 파일

- `ieie_split.json` — 분할 본체 (SHA-256 `d8ef11f05b075ae937567ffd04cc303d2becf90db126b113ae12976a7be610eb`)
- `ieie_split.py` — 표준 라이브러리만 쓰는 로더
- `build_split.py` — `test16/P4/translator-fifo-paper-split/manifest.json`과 `heldout-fifo/plan.json`에서 JSON을 다시 만든다. 영상 수, 역할 간 중복 없음, MOSEv2 역할이 seed 7 분할과 일치하는지 검사한다.

## 이 분할과 다르게 돈 기존 실험 (2026-12-13 점검)

- `test21/theory-192d/exp_ieie_192d_jf.py` — 문서에는 "논문 동일 데이터셋"이라고 적혀 있지만, LVOSv2·MOSEv2 train 폴더에서 200편씩 균등 간격으로 뽑는다. 분할 파일을 읽지 않으므로 MOSEv2 validation·내부 시험 영상이 학습에 섞였을 수 있다.
- `test21/theory-192d/exp_simple_192d_gpu.py` — LVOSv2 train 일부로 적합하고 PUMaVOS만 시험한다.
- `test20` 6방향 J&F — PUMaVOS와 M3-VOS로 평가했다. VOST가 빠지고 M3-VOS가 들어갔다.
- `test21/theory-192d/exp_ieie_exact_full.py` — 이 분할과 같다. 다만 주석의 "MOSEv2 internal-test 166개"는 오기다. 내부 시험은 183편이고 166편은 validation이다.
