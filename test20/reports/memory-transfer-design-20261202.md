# SAM 2.1 메모리 전송 연구 진행 기록

2026-12-02 기준, 6방향 Translator 학습과 전환 후 J&F 평가는 완료했다. 현재 질문은 **첫 프롬프트의 공간 메모리를 하나의 텐서로 변환해 Target에 전달하는 방식이 적절한가**이다. 논의 중인 두 후보는 K/V 경로별 혼합과 마스크 융합 전 특징 전송이다. 두 후보 모두 현재 6방향 Transformer와 조합했을 때의 성능은 아직 측정하지 않았다.

## 첫 프롬프트에 집중하는 이유

Small과 Large가 모두 전환 직후 객체를 잡은 조건에서도 Small → Large 전환은 Large-only보다 PUMaVOS에서 평균 9.04 J&F점, M3-VOS에서 2.26점 낮았다. 손실이 컸던 네 사례에서는 첫 프롬프트의 공간 메모리만 Large 원본으로 교체했을 때 Large-only와의 격차가 0.04점 이내로 줄었다. 이는 실패 위치를 확인하기 위해 Target 원본을 사용한 진단이다. [추적 유지 조건별 통계](small-tracking-conditioned-20261201.md) · [메모리 성분 교체 실험](small-to-large-state-ablation-20261202.md)

오차의 위치도 중요했다. 네 실패 중 세 건은 첫 프롬프트 번역 오차의 크기를 유지한 채 격자 위 위치만 옮겨도 회복됐다. 나머지 한 건인 `heat_corns`에서는 객체와 겹치는 셀만 복구했을 때 61.19 → 98.99점으로 회복됐다. 이 셀들이 차지한 번역 제곱오차는 전체의 2.99%였다. [실패 유형과 원인 진단](translator-failures-20261202.md) · [PUMaVOS와 M3-VOS 비교](pumavos-vs-m3vos-20261202.md)

## Cross-Model KV Cache에서 가져온 발상

Cross-Model KV Cache 논문은 Key에 적용된 RoPE 회전을 되돌려 위치 성분을 분리한 뒤 모델 간 변환을 맞춘다. SAM 2.1의 전송 경계는 투영된 K/V보다 앞에 있다. 현재 경로는 공간 메모리 `maskmem_features`를 변환하고, 공간 위치 인코딩은 Target에서 재생성한다. 시간 임베딩과 RoPE 역시 읽기 단계에서 Target이 적용한다. 여기서 가져올 아이디어는 **어떤 성분까지 변환하고 어떤 연산부터 Target이 맡을지 선택하는 것**이다. [참고 논문](../../01_참고논문/Cross-model_KV_Cache_Transfer.pdf) · [상태 주입 코드](../../vos-memory-translator-nonlinear-refactor/src/vos_memory_inspector/sam2_state.py) · [SAM 2 메모리 읽기](../../sam2/sam2/modeling/sam2_base.py)

## 후보 1. 첫 프롬프트의 Key와 Value에 서로 다른 변환 적용

현재 Target은 같은 번역 메모리에서 Key와 Value를 만든다. Key는 현재 프레임이 어떤 과거 위치를 참조할지 결정하는 데 쓰이고, Value는 그 위치에서 읽을 특징을 제공한다. 기존 Ridge와 Transformer의 출력을 **첫 프롬프트 공간 토큰에만** 아래와 같이 배정하면 두 경로의 영향을 따로 비교할 수 있다. 최근 공간 메모리와 객체 포인터에는 네 조건 모두 기존 Transformer 출력을 쓰고, 위치 처리와 K/V 투영은 Target이 수행한다. [Cross-attention 코드](../../sam2/sam2/modeling/memory_attention.py)

| 조건 | Key 투영에 넣을 메모리 | Value 투영에 넣을 메모리 |
|---|---|---|
| 첫 프롬프트 선형 기준선 | Ridge | Ridge |
| 현재 방식 | Transformer | Transformer |
| 혼합 A | Ridge | Transformer |
| 혼합 B | Transformer | Ridge |

먼저 검토할 후보는 이 네 조건의 비교다. 기존 가중치와 같은 입력으로 Key 쪽만 바꾼 효과, Value 쪽만 바꾼 효과, 둘의 상호작용을 볼 수 있다. 기존 Transformer에는 이미 Ridge로 초기화한 선형층과 비선형 잔차가 있다. 여기서 바뀌는 것은 **두 출력의 사용처**다. 판정 지표는 같은 케이스에서의 Source-only·Target-only 대비 전환 후 J&F이며, `vlog`의 빈 마스크 수와 `heat_corns`의 31프레임 이후 recall은 실패가 어떻게 달라졌는지 판별하는 보조 지표다.

## 후보 2. 첫 프롬프트에서 외관 특징을 옮기고 Target에서 마스크 결합

Small이 첫 프롬프트에서 계산한 영상 특징을 보관하고, 선형 변환으로 Target의 영상 특징을 예측한다. Target의 memory encoder가 이 특징과 원래 프롬프트 마스크를 결합해 첫 공간 메모리를 만든다. 최근 기록과 포인터는 현재 Transformer로 전송한다. 이 방식은 과거 RGB를 Target backbone으로 다시 처리하는 비용을 피하는 대신 첫 프레임 특징을 추가로 보관하고 Target memory encoder를 한 번 실행한다. 기존 구현의 추가 특징 캐시는 bf16 기준 약 2.1~4.7 MB다. [MemoryEncoder 구현](../../sam2/sam2/modeling/memory_encoder.py)

이전 Small → Large 실험에서는 첫 프롬프트를 이 특징 경로로 만들고 최근 기록과 포인터는 선형 변환했다. 기존 선형 메모리 변환 대비 J&F 차이는 PUMaVOS 78건에서 **+3.08점**(95% CI +1.35~+5.14), M3-VOS 110건에서 **+0.06점**(−0.92~+0.90)이었다. 후보 2에서 새로 확인할 부분은 이 첫 프롬프트 경로가 **현재 Transformer로 변환한 최근 기록과 함께** 어느 정도의 전환 정확도를 내는가이다. [기존 특징 전송 실험](../../linear-transfer/runs/feat-path-20261109/README.md)
