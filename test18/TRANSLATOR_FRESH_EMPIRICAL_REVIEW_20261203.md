# SAM 2.1 Translator — 남길 가능성 3가지

수정: 2026-12-03. 기존 28개 후보를 Cursor와 논쟁하고, GPU 0에서 작은 판별용 smoke를 수행한 뒤 **구체적인 개선 신호가 있는 3개만** 남겼다. 제외한 후보의 설명·옛 순위·옛 답변은 이 문서에서 삭제했다. 목록 제외는 과학적 불가능성의 증명이 아니라 현재 연구 자원을 배분하는 결정이다.

| 우선순위 | 남긴 방향 | 추가로 필요한 정보 | 이번 판정 |
|---:|---|---|---|
| 1 | 초기 RGB와 원래 prompt mask로 target의 초기 spatial memory 재생성 | 초기 RGB 1장 + 초기 mask | 가장 직접적인 성능 근거. 배포 성능 우선 경로 |
| 2 | source의 초기 image features와 mask를 target memory encoder에 맞게 변환 | source 초기 trunk features + 초기 mask | Translator의 입력·출력 경계를 바꾸는 연구 경로. 두 실패 영상에서 큰 개선 |
| 3 | 기존 TT memory에서 두 anchor를 선택하고 conditioning으로 승격 | 현재 source/TT memory만 | 추가 RGB·재학습 없이 개선 신호. 조건부로 유지 |

세 방법을 한꺼번에 합치지는 않는다. 1·2는 같은 초기 prompt 공간 메모리를 서로 다른 정보로 재구성하는 대안이다. 3은 메모리 값의 변환 방식보다 target가 어떤 record를 계속 읽을지 바꾼다.

## 1. 이번에 실제로 확인한 결과

### 검사 설계

- Small→Large. `eye_area` object1/switch134, `couple_1_face` object1/switch217, `chair` object1/switch102. 전부 PUMaVOS다.
- 앞의 두 영상은 **기존 결과를 보고 고른 early failure**, chair는 정상 대조다. source가 추적하던 시점에서만 검사했으므로 source 오류·occlusion·장기 상황의 대표 표본이 아니다.
- switch 직후 **16개 실제 프레임**씩, 10개 arm, 총480개 arm-frame을 비교했다. 모두 GT-visible이라 이 검사에서는 scored-frame 수와 실제-frame 수가 같다. native parity용 연속 실행/재주입 대조를 별도로 추가했다.
- 사전 screening 기준: 두 실패 영상에서 각각 ΔJF>0, 두 영상 평균 ΔJF≥2점, 정상 대조 ΔJF≥−0.5점. 기준은 실행 전에 `protocol.json`에 저장했다. 통계적 확증 기준은 아니다.
- GPU 0만 사용. 모델 로딩 후 계측 구간은 **64.33초**, peak allocated GPU memory **2.18 GiB**, exit0. 최대15분 timeout을 걸었으며 GPU 1은 사용하지 않았다. training이나 main run은 실행하지 않았다.

### J&F 측정값과 TT 대비 변화

| 방법 | eye_area JF (ΔTT) | couple_1_face JF (ΔTT) | chair JF (ΔTT) |
|---|---:|---:|---:|
| 기존 Translator TT | 51.48 (+0.00) | 75.16 (+0.00) | 96.27 (+0.00) |
| ① 초기 native spatial만 교체 | 74.48 (+23.00) | 94.52 (+19.36) | 96.69 (+0.42) |
| ② source feature로 초기 spatial 재구성 | 69.96 (+18.47) | 94.56 (+19.40) | 96.60 (+0.33) |
| ③ TT 두 anchor 선택 + conditioning 승격 | 55.40 (+3.92) | 86.86 (+11.70) | 96.30 (+0.03) |
| 대조: 두 native anchor로 재초기화 | 71.48 (+20.00) | 94.78 (+19.62) | 96.74 (+0.47) |
| 대조: 두 native spatial + TT pointers | 71.95 (+20.47) | 94.74 (+19.58) | 96.73 (+0.46) |

**이 검사에서 말할 수 있는 것:** 두 실패 영상에서는 최근 spatial과 모든 pointers를 TT 그대로 둔 채 **초기 prompt spatial만** 바꿔도 큰 개선이 생겼다. 따라서 이 두 사례의 초반 실패를 “source가 이미 놓쳤기 때문”이나 “포인터가 반드시 바뀌어야 해결되는 문제”로만 설명할 수 없다. 기존 TT 값으로도 record 선택과 conditioning 역할을 바꾸면 일부 회복한다.

**말할 수 없는 것:** 초기 prompt가 전체 데이터·모든 시점의 유일한 병목이라는 결론, 학습 loss 하나가 원인이라는 결론, source-bad·장기 재등장에서도 안전하다는 결론. 3개 영상으로 CI나 전체 failure-rate 개선을 추정하지 않는다.

### 동등성·주입 검증

- TT와 native-two-anchor의 **각 프레임 J가 원래 reference와 정확히 일치**했다.
- identity replacement와 additive prompt bias factor1은 TT의 J/F trace와 summary에 정확히 일치했다.
- chair에서 native Large의 연속 추적과 switch state export→inject를 비교했다. 이후16프레임의 **low-resolution mask logits, spatial memory, pointers, J/F/visibility 모두 exact equality**였다. 이 한 clip을 모든 길이·occlusion의 parity로 일반화하지 않는다.
- ①과②는 동일한 initial conditioning spatial tensor만 교체한다. 최근 spatial·모든 pointers 불변을 assertion으로 확인했다.
- attention hook은 첫4,096 tokens가 실제 prompt spatial인지 확인한다. 테스트의 factor는 logits 곱셈이 아니라 **`log(factor)`를 prompt token group에 더하는 방식**이다.
- native-two-anchor와 native-spatial+TT-pointers 대조군의 frame indices, conditioning flags, 유효 record 수를 맞췄다. source의 마지막 유효 record가 TT pointer cache에 존재함도 확인했다.

## 2. 남긴 방법별 판단

### ① 초기 RGB를 target가 다시 읽어 native prompt memory 생성

**실제 변경:** source 추적 전에 제공된 초기 RGB와 원래 mask를 보관한다. switch 시 Large가 그 초기 프레임의 memory를 생성하고, **초기 spatial만** TT state에 넣는다. 최근 spatial·prompt/recent pointers는 기존 T를 유지한다. 이후 GT나 target의 과거 추적 정답 state를 가져오는 oracle이 아니다.

**남긴 이유:** 이번 smoke의 두 실패 영상에서 +23.00/+19.36점, 정상 대조 +0.42점이었다. 초기 spatial만 바꿔도 개선된다는 구체적 개입 근거다. 추가 target encoder 연산과 과거 RGB 접근은 비용으로 계산해야 한다.

별도로, 기존 원시 full-video baseline인 `original_last_visible`는 초기 RGB/GT mask와 source가 마지막으로 예측한 mask/RGB로 **최대2개 native conditioning anchor**를 만든다. 이 baseline은 PUMA78switches/24videos에서 TT 대비 **+8.51점 [95% CI +2.64,+14.65]**, M3 530switches/471videos에서 **+4.30점 [+2.81,+5.80]**였다. CI는 video-cluster bootstrap5,000회, seed7, case-weighted ratio of sums다.

이 full-video 수치는 **초기 spatial만 바꾸는 현재①의 full-video 결과가 아니다**. 2-anchor baseline에는 최근 anchor·pointers·record policy 변화도 포함된다. M3에서 target-only보다 높은 점추정치의 CI는0을 포함하므로 target-only를 유의하게 넘었다고 주장하지 않는다.

**가장 큰 위험:** switch latency와 RGB 보관 계약. 초기 spatial만으로 장기 재등장까지 충분한지 미확인이다. 두 anchor로 늘리면 자동으로 더 좋아진다고 가정하지 않는다. eye_area smoke에서는 초기 native spatial만 교체한 쪽이 native2-anchor보다3.00점 높았다.

**다음 판별:** 같은 영상·같은 switch에서 TT, 초기 spatial-only, 기존2-anchor를 full-video로 비교한다. 초기 spatial-only가 2-anchor 이득의 대부분을 유지하고 switch 비용이 더 작으면 더 단순한 초기-only를 택한다. 승인 전에는 확대 실행하지 않는다.

### ② source feature + 원래 mask → target memory encoder

**실제 변경:** source 초기 image encoder의 stride16/32 trunk features를 보관한다. Small feature를 Large의 top image feature 공간으로 선형변환한 뒤, 초기 mask와 함께 **Large의 memory encoder**를 통과시킨다. 얻은 초기 spatial만 TT state에 넣고 나머지는 그대로 둔다.

이는 source가 이미 mask와 결합해 압축한64D memory를 그대로 회귀하는 구조에서 벗어나, **mask 결합 전 image features를 변환하고 target 고유의 memory 생성 연산을 재사용**하는 방향이다. 현재 smoke 구현은 준비돼 있던 trunk3 map을 사용했으며 새로 학습하지 않았다. target의 실제 과거 RGB는 읽지 않지만 초기 feature/mask cache가 필요하므로 엄격한 기존-memory-only 계약과는 다르다.

**남긴 이유:** 두 실패 영상에서 +18.47/+19.40점, 정상 대조 +0.33점으로 사전 screening 기준을 통과했다. 단순히 “더 풍부한 feature가 좋을 것”이라는 가정에서 실제 동작 신호가 있는 후보로 올라왔다.

같은 초기 RGB·GT mask에서 생성한 target native prompt를 기준으로 spatial MSE도 감소했다:

| 영상 | 기존 TT MSE | Feature 방식 MSE |
|---|---:|---:|
| eye_area | 0.415268 | 0.338244 |
| couple_1_face | 0.369061 | 0.302523 |
| chair | 0.370314 | 0.298302 |

새 입력과 target encoder를 사용하면서 MSE와 JF가 함께 좋아졌다. 이 관측은 loss 변경의 효과나 compressed memory의 MSE가 항상 충분하다는 증명이 아니다. eye_area에서②는①보다4.53점 낮아 아직 재구성 손실이 남는다.

**입력 비용:** Small cache는 `[384,64,64]`와 `[768,32,32]`, 총2,359,296 elements다. bf16으로 저장하면 **4.5 MiB**, float32면9 MiB이며 초기 mask가 별도로 필요하다. “RGB를 저장하지 않으므로 항상 더 가볍다”는 주장은 틀리다. 이번 초기 JPEG의 실제 크기는 eye_area70,103B, couple197,478B, chair51,605B였다. 각 초기 mask는480×720, bit-pack하면43,200B다. JPEG decode와 Large backbone의 switch-time 연산을 줄이는 이점이 feature cache 비용보다 큰지 측정해야 한다. JPEG bytes와 feature tensor bytes는 서로 다른 표현이라는 점도 명시한다.

**Provenance 범위:** 사용 code는 Small trunk→target top256D fitting을 구현하고 Large target config/checkpoint 경로를 제공한다. 저장된 map의 code/weights SHA256을 고정했고 Large encoder와 맞는 shape·finite output을 검사했다. fitting code는 MOSEv2/LVOSv2의 `paired_split=fit`만 선택하며 report의 `n_fit=1500`이다. 그러나 weights payload 자체에 완전한 data-identity receipt가 없고, RGB 내용 중복 및 과거 모델선택 누수까지 검증한 것은 아니다. 이미 이 map을 PUMA/M3에서 평가한 기록도 있어 이 smoke를 unseen validation이라고 부를 수 없다. 확대 검증 전에 train/dev manifest와 checkpoint provenance를 확정한다.

**다음 판별:** 초기 prompt에 한정해 ①·②·TT를 같은 cohort, 같은 source history, 같은 scoring frames에서 비교한다. 최근 memory/pointer translator까지 한 번에 바꾸지 않는다. full-video 이득과 source-good/poor·occlusion·오래된 prompt 조건의 안정성을 확인하고 cached bytes, map/encoder 시간, switch p50/p95 latency를 함께 측정한다.

### ③ TT의 두 record를 선택하고 conditioning으로 승격

**실제 변경:** 현재 TT state의 초기 prompt record와 source의 마지막 유효 record만 남기고, **둘 다 conditioning으로 표시**한다. spatial/pointer 값 자체는 TT 그대로다. 새 RGB·feature cache·재학습이 필요 없다. 이번 세 case에서는 last-valid frame이 모두 switch frame이었다.

**남긴 이유:** 실패 두 영상에서 +3.92/+11.70점, 정상 대조 +0.03점으로 사전 기준을 통과했다. 현재의 state만 전달해야 하는 경우에 시험할 직접적인 개선 후보다.

**해석 제한:** 이것은 “메모리를 줄이기만 하면 좋아진다”는 결과가 아니다. record 제거와 conditioning 승격을 동시에 바꿨다. 승격으로 target의 선택 방식·temporal positional 처리·지속 기간이 달라질 수 있다. 어떤 변화가 이득을 냈는지 아직 분리되지 않았다.

**가장 큰 위험:** source가 잘못 예측한 최근 record를 영속 conditioning anchor로 만들면 오류를 오래 고정할 수 있다. 이번 성공은 source-good인 두 실패 case의 초반16프레임에 한정된다. ①이나②와 결합했을 때 추가 이득이 있다는 증거도 없다.

**다음 판별:** 네 arm `원래 TT / 선택만 / 승격만 / 선택+승격`으로 분리한다. 선택-only는 두 record의 원래 conditioning flags를 유지하고, 승격-only는 다른 record를 제거하지 않는다. source-bad switch, 가려짐,301+ frame 재등장 조건을 포함한다. 좋은 순간의 mask를 고르는 규칙은 source가 실제로 알 수 있는 값으로 고정하고 GT로 선택하지 않는다.

## 3. Cursor와 주고받으며 바뀐 판단

Herdr agent `fresh-translator-review`, Cursor session `d4a519e4-3ec0-4885-896d-a34ec7ce1dd1`, 화면 표시 모델 Gemini 4 Neon 1M High에서 검토했다. 한 번 의견을 받고 끝낸 것이 아니라, **주장 반박 → control 수정 → smoke 결과 전달 → 최종 후보 재선정**을 진행했다.

| 쟁점 | Cursor의 지적 | 내 검증·반론과 최종 반영 |
|---|---|---|
| Feature 방식의 근거 | 처음에는 실제 downstream 근거가 없어 남기기 약하다고 지적 | 같은 prompt tensor만 교체하는 smoke로 검증했다. 두 실패 case의 큰 개선을 제시한 뒤②를 유지 |
| 특징 변화량의 해석 | feature gradient 감소를 실제 경계 손실로 연결 | feature gradient와 mask boundary는 다르다고 반박했고 Cursor가 수용. 그 해석으로 후보를 추가하지 않음 |
| Bias 구현의 해석 | factor가 logits를 곱해 spatial contrast를 바꾼다고 지적 | 실제 code가 `+log(factor)`인 것을 제시했다. Cursor가 이 오해를 수정했고 prefix/identity assertions를 확인 |
| 두 anchor의 혼합 효과 | native spatial과 pointers, record policy가 같이 바뀌면 원인을 구분할 수 없다고 지적 | native-spatial+TT-pointers와 TT-select+promote 대조를 추가.③은 eviction 단독 효과로 부르지 않음 |
| Native parity | ceiling 근처 JF 일치만으로 구현 parity를 주장할 수 없다고 지적 | chair에서 logits·spatial·pointer tensor까지 exact equality 검사 |
| 최종 우선순위 |①·②·③의 screening 신호를 인정하되 장기/source-bad 일반화 금지,③의 승격 위험 강조 |①·②는 정보 요구량별 대안,③은 lifecycle 대조를 통과해야 확대하는 조건부 후보로 유지 |

## 4. 다음 실행 순서와 판정 기준

**이번 smoke 외의 새 GPU 작업은 아직 실행하지 않았다.**

1. **Provenance와 정보 계약 고정.** ①의 초기 RGB,②의 초기 features,③의 memory-only 중 허용되는 payload를 명시한다.②의 학습 manifest/weights 식별과 RGB 중복 감사를 끝낸다. native parity는 현재1개 clip을 넘어서 다른 object·occlusion 조건으로 확대한다.
2. **①·②의 prompt-only 비교를 먼저 확대.** 고정한 development videos에서 같은 switch로 TT/①/②/기존2-anchor를 비교한다. 현재3case의 +18~23점을 전체 기대이득으로 쓰지 않는다. 후보가 ΔJF≥2점이고 video-cluster paired95% CI lower>0, target−arm≥10/20점 failure 수 모두TT 이하, 정상/source-good subset 평균 회귀가0.5점 이내, latency/payload 예산 준수일 때 다음 단계로 진행한다. 여러 개발 후보 중 선택한 CI를 확증으로 포장하지 않는다.
3. **③은 선택과 승격을 분해한 후 확대.** 같은 성능 기준에 더해 source-bad 및 재등장 subset에서0.5점 초과 회귀가 없는지 본다. 장기 tail을 악화시키면 평균 개선이 있어도 배포 후보에서 제외한다.①·②와의 조합은 단독 효과와 안전성이 확인된 뒤 별도로 시험한다.
4. **최종 하나를 고정해 새 video에서 확인.** 현재PUMA/M3는 이미 여러 번 본 자료다. 사용하지 않은 video manifest와 content hashes를 먼저 고정한 뒤 정확도·10/20점 failure·1–30/31–100/101–300/301+ time bins·첫30scored frames·p50/p95 switch latency·cache bytes를 평가한다. 새 holdout을 확보하지 못하면 exploratory 결과로만 보고한다.

현재 선택은 **초기 RGB 접근이 가능하면①**, **target가 과거 RGB를 읽을 수 없지만 source feature를 보관할 수 있으면②**, **기존 memory만 허용되면③**이다. 추가정보와 계산이 다른 방법을 같은 비용의 Translator 교체라고 비교하지 않는다.

## 5. 코드·결과 위치와 재현

- 판별용 script: [`prune_smoke.py`](prune_smoke.py)
- 실행 전 protocol: [`runs/prune-smoke-20261203/protocol.json`](runs/prune-smoke-20261203/protocol.json)
- 점수·trace·gate·hashes: [`runs/prune-smoke-20261203/results.json`](runs/prune-smoke-20261203/results.json)
- 로그: [`runs/prune-smoke-20261203/smoke.log`](runs/prune-smoke-20261203/smoke.log), 종료코드: [`exit`](runs/prune-smoke-20261203/exit)
- 원래 evaluator/TT main run 및 hooks는 수정하지 않았다. 새 script는 별도 결과 폴더만 쓴다. 완료 결과가 있으면 재실행을 거부한다.
- shared feature mapping code/weights와 translator/checkpoint/evaluator hashes는 결과JSON에 기록했다. 본문의 기존 full-video baseline 수치는 `~/cmmt-six-direction-training/six-direction-jf-full.vzL8SW/runs/unseen/{paper-puma,full-m3}/small-to-large/cases/*.json`을 CPU에서 재집계한 것이다.

핵심 파일 SHA256:

```text
c245d395d1fa0d437d188a9c3519e57931d80cef4bb47f3e2e099c3937b23f9c  prune_smoke.py
0ffcdfe72aab94ec589e98885552ed0b5260a847b0c33572985030b9270bbe9f  runs/prune-smoke-20261203/results.json
91d94973617ab281772ae9cafc3e0689ce81a02cfe96c96e1ddf003472de1116  runs/prune-smoke-20261203/protocol.json
```

## 6. Cursor 최종 검토 원문

아래는 축약 문서와 실제 코드·protocol·results를 읽은 최종 답변이다. 답변 중 추가 확인을 요청한 불변성 assertions는 [`followup_methods.py`](followup_methods.py)의 `replace_prompt()`에 실제로 존재하며 다시 확인했다. `RGB-free`는 target가 과거 RGB를 다시 읽지 않는다는 뜻으로 한정한다.②는 source가 초기 RGB를 처리해 만든 features를 보관한다.

```text
  Audit result: No blocking factual or control errors found across
  TRANSLATOR_FRESH_EMPIRICAL_REVIEW_20261203.md, prune_smoke.py,
  protocol.json, and results.json. All reported J&F scores, deltas,
  prompt MSEs, timing (64.33s), peak memory (2.18 GiB), gate outcomes,
  chair 16-frame native parity assertions, and the prune_smoke.py
  SHA256 match the logged artifacts. One minor non-blocking
  verification item: line 43 states recent-spatial and pointer
  immutability for ① and ② was asserted, which is delegated to
  followup_methods.replace_prompt rather than asserted inline in
  prune_smoke.py; confirm those assertions exist there.

  Verdicts on the three retained directions:
  1. Native initial RGB + mask → Large initial spatial (Retain —
     primary performance path): Strongest and cleanest screening
     signal (+23.00 / +19.36 / +0.42 JF vs. TT), properly separated
     from the older 2-anchor full-video baseline. Next gate:
     full-video prompt-only vs. 2-anchor comparison with switch
     latency and RGB-retention costs measured.
  2. Source initial trunk features + mask → Large memory encoder
     (Retain — RGB-free research path): Passed screening (+18.47 /
     +19.40 / +0.33 JF; lower prompt MSE), with cache-size tradeoffs
     (4.5–9 MiB vs. JPEG) and map provenance limits accurately
     documented. Note that eye_area J already decays on frames
     146–150 (0.47–0.52 vs. ①'s 0.59–0.64), reinforcing full-video
     validation after locking train/dev provenance and leak checks.
  3. TT two-anchor select + promote (Retain — conditional memory-only
     path): Passed screening (+3.92 / +11.70 / +0.03 JF) with no extra
     RGB, features, or retraining, and correctly framed as confounded
     selection+promotion on source-good early frames. Must decompose
     select-only vs. promote-only and pass source-bad and 301+
     reappearance safety gates before scaling.
```
