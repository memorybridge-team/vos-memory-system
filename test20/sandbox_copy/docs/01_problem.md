# 1. 과제 배경

## 상황

SAM2.1은 같은 구조에 크기만 다른 네 모델이 있습니다: `tiny`, `small`, `base_plus`, `large`. 이미지 인코더(Hiera backbone)의 크기가 다르고, 그 뒤의 메모리 인코더, 메모리 어텐션, 마스크 디코더도 모델마다 따로 학습되었습니다. 메모리 인터페이스의 **모양(shape)은 네 모델이 같습니다**. spatial memory는 64채널 64×64, object pointer는 256차원입니다. 하지만 **값의 의미(embedding 공간)는 모델마다 다릅니다**.

추적 시나리오는 다음과 같습니다.

1. 비디오의 첫 프레임(prompt frame)에 객체 하나의 마스크가 주어집니다.
2. 작은 모델(source)이 이 객체를 switch frame `t`까지 추적합니다. 프레임마다 메모리 기록(record)이 하나씩 쌓입니다.
3. 프레임 `t`가 끝난 뒤 큰 모델(target)로 바꿉니다. target은 `t+1`부터 자기 이미지 인코더로 프레임을 읽습니다. 과거 정보는 source가 남긴 메모리 뱅크에서 가져와야 합니다.
4. source 메모리는 source의 embedding 공간에 있으므로, target이 읽을 수 있게 **번역**해야 합니다.

방향은 항상 작은 모델에서 큰 모델로 가는 6개입니다.

| source \ target | small | base_plus | large |
|---|---|---|---|
| tiny | ✓ | ✓ | ✓ |
| small | | ✓ | ✓ |
| base_plus | | | ✓ |

## 번역하는 것과 그대로 두는 것

| 필드 | 처리 | 설명 |
|---|---|---|
| `spatial` (spatial memory, `[K,64,64,64]`) | **번역** | 메모리 인코더 출력. 프레임별 객체 마스크와 이미지 특징을 합친 것 |
| `pointer` (object pointer, `[K,256]`) | **번역** | 마스크 디코더의 객체 토큰을 투영한 벡터 |
| `presence_logit` (`[K]`) | 입력으로만 사용 가능 | source가 그 프레임에서 객체가 있다고 본 정도. target에 주입하지 않음 |
| frame index, slot order, conditioning 여부, validity | 그대로 복사 | 어떤 기록이 몇 번째 프레임의 것인지에 대한 정보. 번역하지 않음 |
| positional encoding | target이 새로 계산 | spatial positional encoding(sine)과 temporal encoding(`maskmem_tpos_enc`, `obj_ptr_tpos_proj`)은 target 자신의 것을 씀 |

번역기의 출력은 `spatial`과 `pointer` 두 개입니다. 나머지는 시스템이 알아서 채웁니다.

## 학습 데이터가 만들어진 방식 (중요)

각 case는 (비디오, 객체, switch frame) 하나입니다. 네 모델 각각이 **같은 프레임과 같은 prompt로 처음부터 `t`까지 따로 추적**했고, 프레임 `t` 직후의 메모리 뱅크를 저장했습니다.

- 따라서 한 case의 source 기록 `k`와 target 기록 `k`는 **같은 프레임**의 메모리입니다(frame index, conditioning, validity가 네 모델에서 정확히 같습니다).
- 하지만 각 모델은 자기 마스크 예측으로 메모리를 만들었습니다. 두 모델이 그 프레임에서 서로 다른 마스크를 냈다면, target 메모리는 source가 보지 않은 마스크를 담고 있습니다. 즉 정답(target state)은 "source 메모리를 완벽하게 옮긴 것"이 아니라 "target이 처음부터 추적했다면 가졌을 메모리"입니다.
- 추론은 SAM2 공식 video predictor 방식(bfloat16 autocast, seed 7)으로 했고, 메모리는 target이 실제로 볼 수 있는 기록만 남겼습니다(conditioning 기록 전부 + 가장 최근 non-conditioning 기록 최대 15개).

## 최종 목표

최종 목표는 state를 똑같이 맞추는 것이 아니라 **switch 이후 target의 분할 품질**입니다. switch 뒤 프레임들에서 J&F(region similarity J와 contour accuracy F의 평균)로 잽니다. 이 평가는 샌드박스 밖에서 프로젝트 담당자가 합니다(`04_evaluation.md`). 샌드박스 안에서 쓸 수 있는 점수는 그 대리 지표인 state loss입니다.

## 범위 밖

- SAM2.1 모델 자체(이미지 인코더, 메모리 어텐션, 디코더)는 고정이며 고칠 수 없습니다.
- switch 시점에 프롬프트부터 다시 시작하거나 과거 프레임을 target으로 다시 인코딩하는 방법은 이 과제의 대상이 아닙니다. 과제는 메모리를 입력으로 받는 번역기입니다. 다만 설계 문서에서 이런 대안과 비교해 장단점을 논하는 것은 좋습니다.
