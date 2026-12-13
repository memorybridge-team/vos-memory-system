# SAM2.1 Small → Base+ 선형 translator 구축과 비선형 비교: 실행 계획

작성: 2026-11-13. 이 문서만 읽고 새 세션에서 실행할 수 있게 썼다. 아직 아무것도 실행하지 않았다.

## 1. 목적

"Cross-Model KV Cache Transfer in LLM Families"(Heo et al., arXiv 2608.03893, `01_참고논문/Cross-model_KV_Cache_Transfer.pdf`)의 선형 mapper 절차를 SAM2.1 Small → Base+ 메모리 전달에 적용한다. 그리고 선형 translator가 비선형 translator에 비해 어떤지 본다.

- 비선형 translator는 새로 학습하지도, 실행하지도 않는다. 이전 실행의 case별 점수를 읽어 온다.
- 비교가 엄밀할 필요는 없다. 설정마다 한 번만 실행한다.

## 2. 이미 있는 것과 새로 할 것

선형 절차의 대부분은 2026-11-08 closed-form 실행에 있다. 이번에는 그 실행이 다루지 않은 단계만 더한다.

| 논문 단계 | Small → Base+ 현황 |
|---|---|
| 짝 데이터 | 있음. State catalog `/workspace/states`, fit 22,644 case |
| Closed-form ridge | 있음. `affine`(1×1), `conv3_mean`(3×3 + 공간 평균). `vos/mappers_fp32.pt` |
| Source 입력 확장 (top-k 대응) | 일부. `conv3_mean`은 live J&F가 있다. Feature 경로(`trunk3`)는 Base+에서 상태 R² .853만 있고 live J&F가 없다 |
| 내용이 아닌 항 제거 (RoPE strip 대응) | **없음.** Occlusion embedding과 no-object pointer가 fit에 그대로 들어 있다 |
| 대비 보정 (`vm`) | 있음. conv_vm PUMaVOS 68.98, M3-VOS 62.25 |
| 비선형과 비교 | 숫자는 여러 실행에 흩어져 있다. Refactor Transformer와 한 표에 놓은 적이 없다 |

기존 Base+ target J&F(`runs/closed-form-slb-20261108/REPORT.md` 6·7절):

| 방법 | PUMaVOS (25/50/75 평균) | M3-VOS (50%) |
|---|---:|---:|
| Base+ 단독 | 69.53 | 60.28 |
| Small 단독 | 72.79 | 63.22 |
| affine | 63.46 | 58.70 |
| conv | 64.85 | 60.19 |
| conv_vm | 68.98 | 62.25 |
| paper r2 (비선형, 상태 MSE) | 64.66 | 59.09 |
| e2e3_ctx_f (비선형, fine-tuning) | 66.86 | 61.38 |

Refactor Transformer `tf`(185,664 파라미터, 다른 실행): PUMaVOS 66.45 / 64.32 / 62.25, M3-VOS 59.70.

## 3. 제약

- **GPU 0과 CPU만 쓴다.** GPU 1에서는 다른 세션의 fine-tuning pipeline이 돌고 있다(`/workspace/translator-refactor-20261112/ft/pipeline_g1.sh`). 11-13 01:43 KST에 `e2e_tf` 학습이 1,550 / 12,000 step이었고, 이어서 `e2e_tf_tgt` 학습과 J&F가 모두 GPU 1에서 돈다. 건드리지 않는다.
- 작업을 멈출 때는 PID로 kill한다. ssh로 `pkill -f <pattern>`을 쓰면 ssh shell 자신이 걸려 세션이 끊긴다.
- 기존 run 폴더와 평가기 버전(`experiments_v1`~`v4`)은 수정하지 않는다. 새 폴더에 쓴다.
- GPU 0은 많이 써도 된다. 실행 후 `nvidia-smi`로 전력과 fan을 한 번 확인한다.

## 4. 환경

| 항목 | 값 |
|---|---|
| 접속 | `ssh gpu-server` (NetBird. 시간 초과면 `netbird status` 확인) |
| 서버 작업 폴더 | `W=/workspace/linear-transfer-large-20261108` |
| 로컬 사본 | `종프2/linear-transfer/` (`experiments/`가 서버 `$W/experiments/`와 같다) |
| Fit 환경 | `. /workspace/cmmt-design-review-20261104/env.sh`, `PYTHONPATH=src:experiments` |
| J&F 환경 | `. /workspace/cmmt-design-review-20261104/env28.sh` (torch 2.8) |
| State catalog | `/workspace/states/indexes/catalog.json`, 상태는 `/workspace/states/{small,base_plus,large}/…` |
| SAM2.1 checkpoint | `/workspace/j700qtcgrg/CMMT/checkpoints/sam2.1_hiera_{small,base_plus}.pt` |
| 디스크 | `/workspace` 여유 248 GB (11-13 확인) |

State 파일은 `cmmt.model_state.v1` envelope이고 `canonical_state`에 `spatial_memory`(BF16), `object_pointer`(FP32), `frame_indices`, `validity`, `is_conditioning`, `switch_frame`이 있다. Record별 object score는 저장되어 있지 않다.

## 5. 재사용할 코드

| 파일 (`experiments/`) | 쓰는 부분 |
|---|---|
| `large_closed_form.py` | `Cases`(세 모델 상태 로드와 검증), `Sums`(FP64 충분통계), `moments`·`solve_all`(alpha 선택과 export), `catalog_splits` |
| `test_large_closed_form.py` | 새 테스트의 형식 |
| `variance_gain.py` | 대비 보정 계수. `--mappers`, `--maps S2B:conv3_mean`, `--output` |
| `cond_map_capacity.py` | Fit case를 hash 순서로 고르는 방식 |
| `large_vos_eval.py` (서버 `experiments_v4/`) | Live 평가기. `LIN_TARGET=base`, token `lin:S2B:<spatial>:<pointer>:<group>[:vm]` |
| `feat_vos_eval.py` (서버 `experiments_v4/`) | Token `fcond:<kind>:<inner>`, env `FEAT_MAPS` |
| `run_vos_fcond.sh` | Live 실행 script의 형식 (GPU 0, 한 프로세스, `REVIEW_GPU_FRACTION=0.5`) |
| `summarize_linear_vos.py` | 영상 단위 paired bootstrap 요약. `--join`, `--rename`으로 이전 실행을 같은 case로 붙인다 |

No-object record 판정은 `Sums.add_case`에 이미 있다: `‖pointer − no_obj_ptr‖ < 1e-3·‖no_obj_ptr‖`.

## 6. 단계

### 6.1 기존 결과로 기준 표 만들기 (GPU 없음)

`summarize_linear_vos.py`로 case를 (영상, 객체, 전환)으로 붙인다.

| 행 | 종류 | Case 폴더 |
|---|---|---|
| Small 단독, Base+ 단독, OLV | 기준 | `$W/vos/runs/unseen/base_{pumavos,m3vos}` |
| affine, conv, conv_vm | 선형 | 위 폴더와 `base_{pumavos,m3vos}_gain` |
| paper r2 (457,216, 상태 MSE) | 비선형 | `base_{pumavos,m3vos}`의 method `paper` |
| `tf` (185,664, 상태 loss) | 비선형 | `/workspace/cmmt-design-review-20261104/runs/unseen/tfjf_{pumavos,m3vos}` |
| `e2e3_ctx_f` (Base+를 거친 fine-tuning) | 비선형 | design review `runs/unseen/pumavos*`, `m3vos*` |
| `ft`, `ftt` (fine-tuning한 refactor Transformer) | 비선형 | `ftjf_{pumavos,m3vos}`. `/workspace/translator-refactor-20261112/ft/FT_DONE`이 있을 때만 넣는다. 기다리지 않는다 |

각 폴더의 method 이름은 case 파일을 하나 열어 먼저 확인한다(이번 세션에서 확인하지 못했다). `summarize_linear_vos.py`는 붙인 실행의 `small`·`base` 값이 다르면 `native_mismatches`로 보고한다. 이전 실행 사이에 몇 case가 최대 약 1 달랐으므로, 불일치 수를 보고서에 적는다.

### 6.2 Strip: 측정 후 다시 fit (GPU 0, 약 30분)

새 script `experiments/sb_strip_closed_form.py`. `large_closed_form.py`의 `Cases`, `Sums`, `moments`, alpha 규약을 재사용한다.

배경: SAM2.1은 객체가 없다고 판단한 프레임에서 공간 메모리 전체에 상수 벡터 `no_obj_embed_spatial`(64차원)을 더하고, pointer를 상수 `no_obj_ptr`로 바꾼다. 두 상수 모두 Small과 Base+ checkpoint에 있다(norm: Small 1.66 / 3.02, Base+ 1.52 / 2.74). 이 항은 내용이 아니라 모델별 상수이므로, 논문의 RoPE처럼 fit 전에 빼고 target 것을 다시 넣는다.

1. **측정.**
   - Recent record에서 Small과 Base+의 no-object 판정이 엇갈리는 비율(2×2 표)을 split별로 낸다.
   - 판정된 record의 공간 평균을 `no_obj_embed_spatial`에 투영해, embedding이 실제로 들어 있는지 확인한다.
   - Conditioning record는 따로 확인한다. Mask prompt 프레임은 memory encoder에 object score가 강제로 양수로 들어가 embedding이 더해지지 않는다고 SAM2 코드에서 읽었지만, 데이터로 확인하지 않았다. Base+는 conditioning pointer의 약 28%가 `no_obj_ptr`이다.
2. **Fit.** 측정에서 embedding이 확인된 record에 한해 각 모델의 `no_obj_embed_spatial`을 뺀 뒤 `affine`과 `conv3_mean`을 푼다. Pointer map은 두 모델 pointer가 모두 실제 pointer인 record로만 푼다(공간 통계와 record 집합이 달라지므로 pointer 통계는 따로 누적한다).
3. **Export.** `$W/runs/sb-linear-20261113/mappers_strip_fp32.pt`. 형식은 `mappers_fp32.pt`와 같게 해 평가기가 그대로 읽게 한다. `variance_gain.py`로 이 map의 gain도 만든다.
4. **상태 표.** Strip 전후 R²를 LVOS val, MOSE val, M3-VOS, PUMaVOS, VOST에서 낸다. Strip한 target 기준 R²와 원래 target 기준 R²(추론 규칙을 적용한 뒤)를 구분해 적는다.

추론 규칙: 전환 시점에는 Small의 판정만 안다. Small이 no-object로 판정한 recent record는 Small embedding을 빼고 map을 적용한 뒤 Base+ embedding을 더하고, pointer는 Base+의 `no_obj_ptr`을 그대로 쓴다.

### 6.3 Calibration 크기 sweep (GPU 0, 약 15분, 상태 수준만)

`conv3_mean`을 fit case 200 / 1,000 / 5,000개로 다시 풀고 외부 집합 R²를 낸다. Case는 hash 순서로 고른다. `large_closed_form.py`의 `--limit`은 catalog 앞쪽 행만 가져오므로 쓰지 않는다. 논문의 "500 시퀀스면 충분하다"에 대응하는 확인이고, 비용 비교에 쓴다.

### 6.4 새 선형 변형의 live J&F (GPU 0, 약 2.5~3시간)

서버에 `$W/experiments_v5/`를 만든다. v4 평가기 사본에 `strip:` wrapper token만 더하고 기존 token의 동작은 그대로 둔다. GPU 0에서 shard 2개, `REVIEW_GPU_FRACTION=0.5`. Case는 이전과 같다: PUMaVOS 78 case(25/50/75%), M3-VOS 110 case(`--max-videos 81 --fractions 0.5`).

| Method | 목적 |
|---|---|
| `conv` | 대조. 이전 값과 정확히 같아야 한다 |
| `conv_strip` | Strip의 효과 |
| `conv_strip_vm` | Strip + 대비 보정 |
| `fc_trunk3` | Base+ target의 feature 경로 conditioning record. Map은 `$W/runs/feat-path-base-20261109/feature_maps.pt` |

Tag는 `base_pumavos_strip`, `base_m3vos_strip`. `feat_vos_eval.py`가 Base+ target에서 도는지는 확인하지 않았으므로, 영상 하나로 smoke 실행을 먼저 한다. 안 되면 `fc_trunk3`은 빼고 그 사실을 보고서에 적는다.

참고 시간: Large target에서 4 method, 한 프로세스로 PUMaVOS 51 case 65분, M3-VOS 110 case 183분이었다.

### 6.5 비교 보고서 (GPU 없음)

`linear-transfer/runs/sb-linear-vs-nonlinear-20261113/README.md`에 한국어로 쓰고 서버에 복사한다.

- **정확도.** Method별 J&F와 Base+ 단독·Small 단독·`conv` 대비 차이의 영상 단위 paired bootstrap CI.
- **Ablation (논문 Table 2 형식).** direct → affine → conv3_mean → + strip → + vm.
- **실패 겹침.** 가장 좋은 선형 map과 `tf`, `e2e3_ctx_f`의 case별 (method − Base+)를 비교한다: 순위상관과, −20 미만으로 무너진 case 중 겹치는 수. 비선형이 다른 case를 고치는지, 같은 case를 조금 더 잘하는지 본다.
- **비용.** 파라미터 수, fit 또는 학습 시간(closed form 약 20분, `tf` 학습 약 3.4시간, fine-tuning 1.2~2.5시간), 6.3의 calibration 크기.
- **한계.** 비선형 행은 다른 실행에서 가져왔다. 설정마다 한 번 실행했다.

끝나면 `linear-transfer/runs/small-to-large-overview-20261109.md`에 새 보고서 링크를 더한다.

## 7. 검증

- Strip script 단위 테스트(`test_large_closed_form.py` 형식): 판정된 record가 없으면 strip 해가 일반 해와 같다. Export한 convolution이 행렬 계산과 같다.
- Strip 없이 다시 푼 S→B `conv3_mean`의 development R²가 `runs/closed-form-slb-20261108/results.json`의 0.809와 같다.
- 판정된 Small record가 없는 case에서 `strip:` token의 출력이 wrapper 없는 token과 같다.
- 6.4의 `conv` 대조가 이전 Base+ case 점수를 재현한다(평가기는 결정적이다).

## 8. 하지 않는 것

- 비선형 translator의 학습과 실행.
- 논문의 attention-output cosine과 error concentration 진단. Base+ memory attention에 hook이 필요하고 비선형 모델을 실행해야 한다.
- VOST live J&F. 평가기에 VOST loader가 없다.

## 9. 미리 적어 두는 예상

Strip은 J&F를 거의 바꾸지 않을 수 있다. Recent record는 전환 후 6 프레임 안에 bank에서 빠지고, 이전 부분 교체 진단에서 pointer는 J&F에 거의 영향이 없었다(ptr_only +0.18). 그래도 논문 절차를 끝까지 맞추고 fit에 섞인 상수 항을 빼기 위해 넣는다. 효과가 없으면 없다고 보고한다.
