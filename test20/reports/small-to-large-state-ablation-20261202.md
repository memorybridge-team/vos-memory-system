# SAM 2.1 Small → Large 메모리 성분 교체 실험

2026-12-02 · 6방향 평가 후속 분석

**두 데이터셋에서 손실이 컸던 네 사례 모두 첫 프롬프트의 conditioning 공간 메모리만 Large 값으로 바꾸자 Large-only의 0.04 J&F점 이내로 회복했다.** 이 성분을 번역값으로 유지한 조건에서 recent 공간 메모리와 object pointer 교체로 얻은 가장 큰 개선은 0.40점이었다.

## 전환 이후 J&F

각 교체 열에서는 표시된 성분만 Large가 만든 값으로 바꿨다. 객체 번호는 괄호로 표시했다.

| 데이터셋 | 영상 | Small-only | Large-only | Translator | Conditioning 공간 | Recent 공간 | Pointer |
|---|---|---:|---:|---:|---:|---:|---:|
| PUMaVOS | `vlog` (2) | 85.49 | 66.59 | 8.39 | **66.58** | 8.46 | 8.39 |
| PUMaVOS | `half_face_1` (1) | 79.91 | 80.61 | 58.94 | **80.58** | 59.23 | 58.04 |
| PUMaVOS | `chair` (1) | 96.43 | 96.28 | 95.94 | 96.28 | 95.97 | 95.95 |
| M3-VOS | `0152_solidify_water_4` (1) | 98.18 | 98.58 | 15.43 | **98.54** | 15.80 | 14.60 |
| M3-VOS | `0255_heat_corns_2` (1) | 99.17 | 99.02 | 61.19 | **99.03** | 61.19 | 61.19 |
| M3-VOS | `0005_open_cup_7` (1) | 99.05 | 99.10 | 99.10 | 99.11 | 99.09 | 99.10 |

`heat_corns`에서는 첫 30프레임의 J&F가 Translator 98.75와 Large-only 98.73으로 비슷했다. 31프레임부터 끝까지는 Translator가 41.76으로 하락했고, conditioning 공간 메모리를 교체한 조건과 Large-only는 각각 99.17이었다. 이 사례의 손실은 교체 직후 30프레임만 평가하면 드러나지 않는다.

여섯 사례에서 기존 Small-only, Large-only, Translator의 J·F·J&F와 프레임 수를 재현했다. Large 자체 상태를 새 세션에 주입했을 때 주석이 있는 전환 이후 프레임별 J와 F가 Large 연속 추론과 일치했다. 표에는 전체 1,336개 GT 가시 프레임의 사례별 평균을 표시했다. [8개 교체 조합과 프레임별 결과](small-to-large-state-ablation-20261202.json)

## 평가 설계

Small-only와 Large-only가 전환 직후 각각 IoU 0.5 이상을 기록한 기존 케이스 중 PUMaVOS와 M3-VOS에서 세 건씩 골랐다. 데이터셋별로 전환 손실이 큰 두 건과 전환 점수가 Large-only에 가까운 한 건을 포함했다. 여섯 건 모두 50% 전환이다. 이 표본의 역할은 전환 실패의 원인을 사례별로 진단하는 데 있다. [기존 추적 유지 조건 집계](small-tracking-conditioned-20261201.md)

기존 Translator의 전환 상태에서 다음 세 성분을 한 개씩 또는 조합으로 교체했다. 교체에는 같은 객체와 전환 시점에 Large-only 추적이 생성한 상태를 사용했다.

1. **Conditioning 공간 메모리.** 첫 GT 프롬프트 프레임의 공간 메모리.
2. **Recent 공간 메모리.** 전환 시점에 보존된 비conditioning 공간 메모리.
3. **Object pointer.** Conditioning과 recent 기록의 객체 포인터 전체.

세 성분의 교체 여부를 모두 조합한 8개 조건을 평가했다. 각 케이스에서 Small-only, Large-only, 기존 Translator 점수를 본평가 결과와 대조했다. Large 상태 전체를 새 Large 세션에 주입한 대조군도 평가했다. 모든 조건은 전환 이후 동일한 GT 가시 프레임을 채점했다. Large 상태 교체는 성분별 영향을 확인하기 위한 진단이다. [실행 코드](small_to_large_state_ablation.py)
