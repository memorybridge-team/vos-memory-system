# SAM2.1 메모리 번역기(Translator) 설계 샌드박스

이 폴더는 **번역기 모델을 새로 설계하기 위한 독립 작업 공간**입니다. 설계에 필요한 문제 정의, 데이터, 학습·평가 도구를 담았습니다. 이전 설계와 그 평가 결과는 의도적으로 빠져 있습니다.

## 과제 한 줄 요약

작은 SAM2.1 모델로 비디오 객체를 추적하다가, 중간 프레임(switch frame)에서 더 큰 SAM2.1 모델로 바꿔 추적을 이어갑니다. 이때 작은 모델이 쌓아 둔 **메모리 뱅크(spatial memory와 object pointer)**를 큰 모델이 바로 쓸 수 있는 형태로 바꾸는 **번역기**를 설계합니다. 방향은 6개입니다: tiny→small, tiny→base_plus, tiny→large, small→base_plus, small→large, base_plus→large.

## 읽는 순서

1. `docs/01_problem.md`: 과제 배경, 무엇을 번역하고 무엇을 그대로 두는가
2. `docs/02_state_format.md`: 텐서 형식과 SAM2.1이 메모리를 읽는 방식
3. `docs/03_data.md`: 데이터 split, 규모, 통계, 기준선
4. `docs/04_evaluation.md`: 샌드박스 안의 점수(state loss)와 밖에서 하는 최종 평가
5. `docs/05_constraints.md`: 하드웨어, 추론 조건, 작업 규칙
6. `docs/06_deliverables.md`: 제출할 것
7. `docs/07_design_process.md`: 설계 절차 (데이터 분석 → 설계 고정 → 실험 → 숨긴 채점). **반드시 따릅니다.**

## 폴더 구조

```text
SANDBOX/
├── README.md
├── docs/                 과제 문서 (위 순서대로)
├── sandbox/              데이터 로더, 점수, 학습·평가 도구 (수정 금지: metric.py, data.py)
├── translators/          설계안을 넣는 곳 (translators/<이름>/)
├── experiments/          학습 결과와 로그를 넣는 곳
├── submissions/          숨긴 검증 채점 제출 (docs/04_evaluation.md)
├── feedback/             채점 결과 (담당자가 씀)
├── data/                 state pair (git에 포함하지 않음)
│   ├── manifest.jsonl    case별 메타데이터
│   ├── stats.json        train split 통계, 정규화 scale, 기준선
│   ├── splits/           mini_train.txt, mini_dev.txt (dev_select, dev_confirm은 sandbox/splits/)
│   └── states/<model>/<key>.pt
├── third_party/sam2/     SAM2 공식 코드 (upstream commit 2b90b9f, 수정 없음, 가중치 없음)
└── env.sh                Python 환경
```

## 빠른 시작

```bash
cd ~/SANDBOX && . ./env.sh
# 학습하지 않는 기준선 점수 (dev split)
python -m sandbox.evaluate --direction tiny:large --factory sandbox.baselines:copy
# 작은 split으로 빠르게 돌려보기
python -m sandbox.train --direction tiny:large --factory translators.<이름> \
    --train-split mini_train --dev-split mini_dev --out experiments/<이름>/smoke --epochs 1
```

## 규칙

- 설계의 근거는 **이 폴더 안의 데이터와 코드, 그리고 일반적으로 공개된 지식(논문, 교과서)**에서만 찾으세요.
- 이 프로젝트의 이전 결과, 저장소, 노트를 찾으려 하지 마세요. 이 폴더 밖의 파일 시스템을 읽지 마세요.
- `sandbox/metric.py`와 `sandbox/data.py`는 고치지 마세요. 다른 손실이나 로더가 필요하면 `translators/<이름>/` 안에 새로 만드세요.
- `data/`는 읽기 전용으로 다루세요.
- GPU 사용 규칙은 `docs/05_constraints.md`를 따르세요.
