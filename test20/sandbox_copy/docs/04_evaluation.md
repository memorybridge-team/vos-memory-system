# 4. 평가

## 샌드박스 안: state loss

`sandbox/metric.py`의 정의를 씁니다.

```text
state_loss = mean_r[ spatial_err(r) ] / s_spatial^2 + mean_r[ pointer_err(r) ] / s_pointer^2
```

- `r`은 target의 valid 기록 전부입니다(`spatial_used`가 아닌 기록 포함).
- `s_*`는 target 모델의 train RMS입니다. 모든 값을 0으로 예측하면 약 2.0입니다.
- 보조 지표로 conditioning/non-conditioning, `spatial_used`/unused, source presence 있음/없음별 값도 보고합니다.
- 실행: `python -m sandbox.evaluate --direction <s>:<t> --factory <모듈> --checkpoint <파일> --split dev`

모델 선택(epoch, 하이퍼파라미터)은 `dev_select` split으로 하고, `dev_confirm`은 설계를 고정한 후보마다 한 번만 보세요(`docs/07_design_process.md`). 학습 손실은 state loss와 달라도 됩니다(예: `spatial_used` 기록에 가중치, 다른 거리 함수). 단, 보고는 항상 위 state loss로 합니다.

## 숨긴 검증 채점 (제출 → 피드백)

설계 중간에 숨긴 검증 데이터로 채점을 받을 수 있습니다. `submissions/README.md`의 형식으로 제출하고 담당자에게 알리세요.

- 돌려받는 정보는 **방향별 state loss 하나(소수 셋째 자리)**뿐입니다. 실패하면 `error`만 돌려주고 오류 내용은 주지 않습니다. 세부 분해, case별 값, 데이터는 주지 않습니다. 제출 전에 `dev`에서 같은 명령이 끝까지 도는지 확인하세요.
- 채점 횟수는 **전체 10회**로 제한됩니다. 하이퍼파라미터 조정은 `dev`로 하고, 채점은 설계안을 비교할 때만 쓰세요.
- 채점에는 담당자가 보관한 원본 `sandbox/` 코드를 씁니다. 이 폴더의 `sandbox/`를 바꿔도 채점에는 반영되지 않습니다.

## 샌드박스 밖: 최종 평가 (프로젝트 담당자가 수행)

제출된 설계는 담당자가 샌드박스에 없는 데이터로 평가합니다.

1. **숨겨진 validation split의 state loss**: 학습 데이터와 다른 비디오들. 위와 같은 정의.
2. **외부 벤치마크 2개의 J&F**: 학습 데이터와 출처가 다른 비디오 데이터셋. 정해진 switch frame에서 번역기를 한 번 실행하고, 이후 target이 끝까지 추적한 마스크를 정답과 비교합니다. 비교 대상은 "target이 처음부터 추적한 경우"와 다른 handoff 방법들입니다.

외부 벤치마크 결과는 설계가 확정된 뒤에만 측정하며, 설계 과정에는 돌려주지 않습니다.

state loss가 낮다고 J&F가 반드시 높지는 않습니다. 설계 문서에서 state loss의 어떤 부분이 추적 품질에 중요할지, 그 근거와 함께 가설을 세워 주세요. 예를 들어 어느 기록, 어느 성분, 어떤 종류의 오차가 중요한지입니다.
