# test24 — 메모리 시각화 (Small → Large)

R²나 J&F 같은 숫자 대신 SAM 2.1 메모리(`maskmem_features` 64×64×64, `obj_ptr` 256)를 그림으로 본다. 변환 단계별로 같은 좌표계에 놓고 비교한다. (2026-12-16)

- 입력: gpu-server `/workspace/states`의 기존 state(S, L의 독립 rollout)와 이미 학습된 변환기. 새로 학습하거나 선택하는 것은 없다.
  - Transformer translator: `~/cmmt-six-direction-training/small-to-large/train/paired_translators.pt` (test20)
  - 닫힌형 선형 map: `/workspace/linear-transfer-large-20261108/vos/mappers_fp32.pt`의 `S2L conv3_mean shared` (보고서의 "conv")
- 사례: PUMaVOS(논문 분할의 test) 2개. 시각화만 하고 학습·선택에는 쓰지 않았다.
  - `dog_tail` obj1 switch636: 선형 map 주입 후 J&F 0.847 → 0, cond R² 0.730
  - `billie_hair` obj1 switch212: 0.916 → 0.914, cond R² 0.745

## 실행

```bash
# gpu-server: 텐서 덤프 (서버에 matplotlib 없음)
cd ~/cmmt-six-direction-training && . ./env.sh && cd ~/memory-viz-20261216
python3 server_dump.py PUMaVOS/validation/pumavos_dog_tail_obj1_switch636 pumavos_dog_tail_obj1_switch636.npz [small-to-large]
# 로컬: 그림
scp 'gpu-server:memory-viz-20261216/*.npz' cache/
.venv/bin/python viz.py cache/*.npz        # -> figures/
```

로컬 `.venv`는 `uv venv -p 3.12 .venv && uv pip install torch numpy matplotlib pillow`로 만든다 (viz.py는 numpy·matplotlib·PIL만 쓴다).

## 그림

| 파일 | 무엇을 보나 |
|---|---|
| `_1_stages` | 각 단계 메모리를 **Large 메모리의 PCA 3축 = RGB**로 칠한다. 직접 복사 → stitch(선형) → Transformer 출력 → 닫힌형 선형 → Large 정답. 같은 기저라서 색이 같으면 같은 표현이다. 2열만 Small 자체 PCA |
| `_2_error` | 위치별 오차 ‖ŷ−y‖² ÷ Large 위치당 분산, 위치별 코사인 |
| `_3_records` | record(프레임)별 공간 R²와 포인터 코사인 |
| `_4_scatter` | conditioning record의 4096개 위치를 Large PC1–PC2에 찍고 객체(GT)/배경을 색으로 구분 |
| `_6_object_axis` | Large의 객체 방향(객체 평균 − 배경 평균)으로 투영한 **객체 점수 지도**와 분포, 분리도 d′ |
| `_5_attn` | Transformer translator 내부 attention (객체/배경 query) |
| `_7_residual` | 차이 L−T(S)를 차이 자체의 PCA로 칠한 그림, Large 주성분 축별 복원 R², 오차가 몰린 축 구간 (`residual.py`) |

## 그림에서 보인 것

1. **직접 복사가 실패하는 모습이 보인다.** Small 메모리는 자체 기저에서는 장면 구조가 뚜렷하다. Large 기저에 그대로 놓으면 거의 단색이 되고, 객체 점수 분리도도 d′ 0.45 / −0.67에 그친다. 정보가 없어서가 아니라 좌표계가 다르기 때문이다.
2. **변환은 두 단계로 일어난다.** stitch(선형 한 층)만 거쳐도 장면 구조가 Large 색으로 바뀐다 (R² 0.38–0.46, d′ ≈ 4). Pre-LN 블록이 대비와 크기를 키운다 (R² 0.75, d′ ≈ 4.9). 닫힌형 선형 map은 Transformer 최종 출력과 거의 구별되지 않는다.
3. **남는 오차는 점 격자 모양이다.** Large 메모리에는 규칙적인 고노름 점 패턴이 있다. 변환된 메모리에는 이 패턴이 없고, 오차 지도의 밝은 점도 같은 위치에 있다. Small 입력에서 만들 수 없는 Large 백본 고유의 성분으로 보인다 (`01_참고논문/translator-design-refs/30_Yang2024_Denoising_Vision_Transformers.pdf` 참고).
4. **dog_tail 붕괴는 변환 오차가 아니라 Small의 추적 상태가 옮겨온 것이다.**
   - 최근 record(frame 636)의 객체 점수 지도를 보면, 변환된 메모리에는 왼쪽 아래 의자 다리에 강한 "객체" 신호가 있다. Large 자기 메모리에는 이 신호가 없다.
   - 포인터도 같은 이야기다. 전환 전 15개 record에서 Large 포인터는 모두 같은 벡터(norm 2.9, 서로 코사인 1.0)다. 즉 Large는 꼬리가 안 보인다고 판단했다. 반면 Small 포인터는 객체가 있다는 쪽이고, 변환 후 Large와의 코사인은 ≈ 0이다.
   - 실제 점수와도 맞는다. 이 사례는 Small 단독도 전환 후 J&F 0.0이고, olv·affine·conv 모두 0이다 (`linear-transfer/runs/closed-form-slb-20261108/vos/cond_record_analysis_large.json`).
   - 따라서 cond R²(0.730)는 정상 사례(0.745)와 거의 같지만, 붕괴 원인은 conditioning record가 아니다. 붕괴한 다른 사례(vlog obj2·obj3, half_face_2)도 Small 단독 점수와 객체 점수 지도로 같은 원인인지 확인해야 한다.
5. **PCA-RGB로는 Transformer와 Large가 비슷해 보이지만, 차이는 보이지 않는 축에 있다.** RGB는 Large 주성분 1–3번(분산의 27–32%)만 보여 준다. 축별 복원 R²는 1–3번이 0.82–0.83이고, 11–30번은 0.61–0.65로 떨어진다. Transformer 오차의 43–51%가 11–30번 축에 있다. dog_tail에서는 Large 분산이 거의 없는 31–64번 축에 오차의 12%가 들어간다(이 구간 R² −0.36). 이 사례의 Large 메모리는 약 35개 축 안에 들어 있어 보이는데, 변환기가 Large가 쓰지 않는 방향으로 에너지를 넣는다는 뜻이다(사례 단위 PCA라 일반화는 확인 필요).
6. billie_hair는 모든 단계에서 객체 영역이 제자리에 있고, 최근 record 포인터 코사인도 0.8–0.96이다.

## 한계

- 사례 2개, 방향 1개(S→L). 다른 사례나 방향은 `server_dump.py` 인자만 바꿔 돌리면 된다. Base+ 대상은 `small-to-base_plus`이다.
- PUMaVOS GT는 첫 프레임에만 있어서, 객체/배경 구분과 객체 방향은 conditioning record 기준이다.
- PCA 3축은 Large 분산의 27–32%만 담는다. 객체 신호처럼 작은 성분은 `_6_object_axis`에서 본다.
- 객체 점수는 Large에서 SAM2가 실제로 읽는 정보의 1차원 요약일 뿐, memory attention이 이 방향을 쓴다는 보장은 없다.
