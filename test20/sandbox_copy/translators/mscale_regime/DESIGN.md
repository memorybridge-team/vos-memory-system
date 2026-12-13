# Translator Design Specification: `mscale_regime` (Stage 2 Fixed Design)

> 절차 준수(`docs/07_design_process.md`): 본 문서는 단계 1 데이터 분석([findings.md](file:///home/gemini/SANDBOX/experiments/findings.md), `F1`–`F14`)에 근거해 학습 전에 구조를 고정한다. 근거 finding이 없는 요소는 포함하지 않으며, 모든 구조 요소에 대해 `dev_select`에서의 ablation 방법과 예상 손해를 명시한다.

---

## 1. 구조 요소–근거 Finding–Ablation 표 (필수 고정표)

예상 손해(`dev_select state_loss`)는 `tiny->large` 기준이며, 단계 1의 보수적 노이즈 기준선은 `1σ = 0.0010` (`2σ = 0.0020`, `F1`)이다.

| 구조 요소 | 근거 finding | 이 요소를 빼면 예상되는 손해 (`dev_select` state loss) | 빼 보는 방법 (ablation) |
|---|---|---|---|
| **D1. 6방향 동일 구조 + 방향별 독립 가중치** (가중치 비공유) | `F11`(6×6 직접 전이 오차 spatial `1.23–101.0`, pointer `1.34–4.98`, `\|cos(W)\| ≤ 0.062`), `F12`(공유 잠재공간 `D_t@E_s` `d=64`도 6방향 평균 spatial `+0.0068`, pointer `+0.0114` 손해) | `+0.018` 이상 (공유 잠재공간 강제 시 spatial `+0.007` + pointer `+0.011`) | 방향 공유 잠재공간 어댑터(`E_s`, `D_t`)로 대체해 `tiny->large` 및 `base_plus->large` 비교 |
| **S1. Spatial `1×1` 선형 skip 연결** (`Conv2d(64, 64, 1)`) | `F6(a)`(`S1` 0.7285 → `exact_1x1` 0.2614, `-0.4671`), `F11`(1×1 선형이 6방향 spatial 분산의 65–84% 설명) | `+0.003 ~ +0.015` (최적화 불안정·선형 기저 정렬 지연; 단독 제거 시 비선형 경로가 선형 변환까지 떠안음) | `self.skip(x)`를 제거(`0`으로 대체)하고 동일 학습 조건에서 비교 |
| **S2. Spatial 다중스케일 밀집 3×3 U-Net** (`64→32→16→8→16→32→64`, 폭 `[64, 96, 144, 192]`, 스케일당 `ResBlock3x3` 1개 + 8×8 bottleneck 전역 풀링, 단일 기록 독립 처리) | `F5`(공간 자기상관 lag 16까지 잔존, `large` 고주파 에너지 30.9%), `F6(a)`(`exact_1x1` 0.2614 → `exact_3x3` 0.2278 → `C0_S6` 0.1835), `F6(b)`(밀집 3×3이 통제된 7×7 DW를 4방향 `-0.0050~-0.0125` 앞섬, UNet이 4방향 `-0.0014~-0.0033` 앞섬), `F13`(고정 스텝 `N=3,443`에서 `UNet`이 `S6`을 `-0.00539±0.00062` 앞섬) | `+0.005 ~ +0.006` (단일 스케일 3×3 ResNet `S6`로 축소 시; 선형 `3×3`까지 축소 시 `+0.055+`) | (a) 다운샘플링·전역 bottleneck 제거하고 단일 스케일 3-block 3×3 ResNet(`C0_S6`)으로 대체, (b) 8×8 전역 평균 풀링만 제거 |
| **S3. Spatial 출력단 경량 메타데이터 채널 이동** (`MLP(5→32→64)`, zero-init, 출력에 `(1, 64, 1, 1)` 가산) | `F3`(존재 불일치 기록의 spatial 오차가 `+0.047~+0.067` 높고 `no_obj_embed_spatial` 이동량이 `0.050~0.069`), `F6(b)`(`meta` 추가 시 4방향 모두 `pres_disagree` 오차 `-0.0041~-0.0053` 감소; 단, UNet 내부 모든 블록 FiLM은 `tiny->large` `N=250`에서 `agree`를 `+0.0012` 악화시켜 출력단 가산으로 최소화) | 전체 `+0.0002 ~ +0.0008` (존재 불일치 부분집합 `pres_disagree`에서는 `+0.004 ~ +0.005`) | 출력단 `meta_bias` 모듈을 제거(출력에 0 가산)하고 전체 및 `pres_disagree` 오차 비교 |
| **P1. Pointer 2-체제 분리(`conditioning` / `nonconditioning`) + 학습 가능 상수 `no_obj_ptr`** | `F3`(`presence_logit ≤ 0`일 때 네 모델 모두 pointer 분산 정확히 `0.000000`), `F4`(`cond` vs `nc_pres` 평균 거리 `0.96–1.46`, `tiny` 100%·`base_plus` 31.8% conditioning 포인터가 `no_obj_ptr`로 붕괴), `F7`(`P2` 0.4363 → `P2c` 0.3933, `cond` 0.3958 → 0.0469) | `+0.035 ~ +0.045` (`cond` 및 `source_absent` 오차 급증) | 체제 분리와 `no_obj_ptr` 상수 분기를 제거하고 단일 헤드 `P2`로 대체 |
| **P2. Non-conditioning 소프트 존재 게이팅** ($\hat{y}_{\text{nc}} = \hat{p}\cdot \hat{y}_{\text{pres}} + (1-\hat{p})\cdot v_{\text{no\_obj}}$, $\hat{p}=\sigma(\text{Linear}(5, 1))$) | `F3`(존재 불일치 2.8%가 pointer 오차의 10.3% = `0.0395` 차지), `F10`(`source_presence_logit`+메타 로지스틱 확률 AUROC `0.9936–0.9974`, 소프트 게이팅으로 4방향 모두 `-0.0026 ~ -0.0057` 추가 개선; 고차원 특징 추가 시 Brier 악화) | `+0.003 ~ +0.006` (4방향 일관 손해) | 소프트 확률 $\hat{p}$ 대신 하드 임계값 `(source_presence_logit > 0).float()`로 대체 |
| **P3. Pointer 저랭크 선형 사상(`256+5 → 48 → 256`) + 입력 표준화 버퍼** (MLP 미사용) | `F5`(256차원 pointer 유효 랭크 `7.4–10.1`, 상위 32 PC가 99.9% 설명), `F7`·`F13`(고정 스텝 `N=3,443`에서도 단일 기록 비선형 MLP `0.3854`가 닫힌해 체제 선형 `0.3744`에 `+0.0110±0.0031` 열위; SGD 미수렴 `+0.0101`은 조건수 불량 때문) | `+0.005 ~ +0.015` (입력 표준화/저랭크 규제 제거 시 과적합 또는 SGD 미수렴 발생; 사상 자체 제거 시 `+0.25+`) | (a) 저랭크 `r=48`을 full-rank `Linear(261, 256)`으로 교체, (b) `train` 표준화 버퍼 제거 |
| **P4. `source_spatial` 4종 통계 요약 → Pointer 잔차 경로** (`[mean, std, max, energy_wmean]` 256차원 → 저랭크 선형 `256 → 32 → 256`, zero-init, `cond` 및 `nc_pres` 각각) | `F4`(`tiny` 100%·`base_plus` 31.8% conditioning 포인터 정보 0), `F9`(2단계 잔차 Ridge에서 4방향 모두 `CI95 < 0` 개선: `tiny->large -0.0028`, `base_plus->large -0.0071`, `small->large -0.0044`, `tiny->small -0.0008`; 특히 `cond` 오차 49–56% 감소) | `+0.002 ~ +0.007` (`conditioning` 포인터 단독으로는 `+0.023 ~ +0.026`) | `source_spatial` 요약 잔차 경로를 제거(출력 0)하고 전체 및 `conditioning` 오차 비교 |
| **P5. 기록 간 Pointer 문맥 잔차 경로** (LOO `present` 평균 포인터 256d + non-conditioning 인접 프레임 포인터 평균 256d + LOO 존재 통계 3d → 저랭크 선형 `515 → 32 → 256`, zero-init, `cond` 및 `nc_pres` 각각) | `F9`(버그 수정 2단계 잔차 Ridge에서 4방향 모두 `CI95 < 0` 개선: `tiny->large -0.0029`, `base_plus->large -0.0024`, `small->large -0.0025`, `tiny->small -0.0009`; `P4+P5` 결합 시 `tiny->large -0.0045`, `tiny->small -0.0023`) | `+0.002 ~ +0.003` (`cond`와 `nc_pres` 모두 악화) | 기록 간 문맥 잔차 경로를 제거(출력 0)하고 단일 기록 포인터로 축소 비교 |

---

## 2. 의도적으로 제외한 요소와 근거

단계 1에서 이득이 없거나 악화된 요소는 초기 설계에서 명시적으로 배제한다.

| 제외한 요소 | 제외 근거 finding |
|---|---|
| `source_pointer → target_spatial` 입력 | `F8`: `source_pointer` 단독은 spatial 분산의 3.3%만 설명(`0.7233`), spatial ConvNet에 FiLM 추가 시 `tiny->large +0.0011`, `base_plus->large -0.0006`으로 무효과. |
| Spatial 기록 간 attention / temporal mixing | `F8`: `cross_global` 무효과(`+0.0002` / `-0.0006`), `cross_spatial`도 `tiny->large +0.0005` 무효과. |
| Spatial 2D 좌표 채널 `(y, x)` | `F6(b)`: `S6`에 좌표만 추가(`C2`) 시 `+0.00046±0.00017` 악화, UNet(`S8->S9`)에서도 `+0.0004~+0.0009` 악화(zero-padded 다중스케일 conv가 경계 위치 정보를 이미 흡수). |
| Spatial `7×7` depthwise conv 블록 | `F6(b)`: 동일 깊이·폭·LR 통제 시 밀집 `3×3`(`C1`)이 `7×7` DW(`C4`)보다 4방향 모두 `-0.0050 ~ -0.0125` 우수. |
| Spatial UNet 내부 모든 블록 FiLM | `F6(b)`: `C6_unet_plus_meta - C5_unet_base = +0.00116±0.00019`(`tiny->large`, `N=250`). 대신 출력단 경량 채널 이동(`S3`)으로 제한. |
| Pointer 비선형 MLP (`P3`~`P5`) | `F7`, `F13`: `N=250`에서 심각한 과적합(`0.4137–0.4767`), `N=3,443`에서도 단일 기록 MLP(`0.3854`)가 닫힌해 체제 선형(`0.3744`)에 `+0.0110±0.0031` 열위. |
| Pointer 기록 간 Transformer (`Q4a_pt_cross_*`) | `F9`: 4.5M–5.6M Transformer는 `N=250`에서 과적합(`0.4005–0.4028`)된 반면, 결정론적 LOO 풀링+인접 프레임 평균 선형 잔차(`P5`)가 과적합 없이 일관 개선(`0.3803`). |
| Pointer 존재 게이트에 고차원 `s_pt`/`sp_feat` 투입 | `F10`: 5차원 로지스틱(`P_from_logit`, Brier `0.0148–0.0233`)에 고차원 특징 추가 시 4방향 모두 AUROC·Brier·soft-gate 성능 악화. |

---

## 3. 상세 구조 및 입출력 계약

`sandbox/interface.py` 계약을 그대로 따른다: `translators/mscale_regime/__init__.py`가 `build(direction) -> nn.Module`을 노출하며, `forward(batch)`는 8개 허용 입력만 읽어 `(spatial [N,K,64,64,64], pointer [N,K,256])`을 반환한다.

### 3.1 공통 메타데이터 벡터 (`meta`, `[N, K, 5]`)
기록 `k`마다 다음 5개 스칼라를 구성한다:
1. `is_conditioning` (`{0, 1}`)
2. `(source_presence_logit > 0)` (`{0, 1}`)
3. `sigmoid(source_presence_logit)` (`(0, 1)`)
4. `clamp(source_presence_logit, -10, 10) / 10` (`[-1, 1]`)
5. `log1p(clamp_min(frame_offset, 0)) / 5`

*(소프트 존재 게이트 `P2`에는 `is_conditioning`을 제외한 `[source_presence_logit / 10, sigmoid(source_presence_logit), clamp(source_presence_logit, -10, 10) / 10, log1p(frame_offset) / 5, K_valid / 16]` 5개 스칼라를 넣는다.)*

### 3.2 Spatial 번역기 (`SpatialUNet`, 약 3.18M 파라미터)
- **처리 단위**: 유효 기록(`valid=True`)만 추출해 `[M, 64, 64, 64]` 배치로 독립 처리(padding 계산·오염 0).
- **선형 skip (`S1`)**: `Conv2d(64, 64, 1)`
- **다중스케일 U-Net 본체 (`S2`)**:
  - Encoder: `64×64 (ch=64)` → stride-2 `32×32 (ch=96)` → stride-2 `16×16 (ch=144)` → stride-2 `8×8 (ch=192)`. 각 해상도에 `ResBlock3x3` (GroupNorm(8) + GELU + Conv3×3 + GroupNorm(8) + GELU + Conv3×3) 1개.
  - Bottleneck 전역 문맥: `8×8` 특징의 공간 평균 풀링(`192`) → `Linear(192,192) → GELU → Linear(192,192)` → `8×8`에 브로드캐스트 가산.
  - Decoder: bilinear 2× 업샘플 + encoder skip concat + `Conv3×3` + `ResBlock3x3` (`16×16`, `32×32`, `64×64`) → `GELU → Conv2d(64, 64, 1)` (출력 conv는 작은 스케일 또는 0 초기화로 안정적 시작).
- **출력단 메타 채널 이동 (`S3`)**: `Linear(5, 32) → GELU → Linear(32, 64)` (마지막 층 zero-init) → `[M, 64, 1, 1]` 가산.
- **최종 출력**: `skip(x) + unet_residual(x) + meta_bias(meta)`.

### 3.3 Pointer 번역기 (`RegimeCrossPointer`, 약 0.17M 파라미터)
Spatial U-Net과 파라미터·기울기가 완전히 분리된다(입력으로 원시 `source_spatial` 통계만 사용).
- **입력 특징 추출 (모두 `valid` 마스크 준수, padding 무오염)**:
  1. `pt_in` (`[N, K, 261]`): `[source_pointer (256), meta (5)]`
  2. `sp_feat` (`[N, K, 256]`): 유효 기록의 `source_spatial`에서 `[mean(64), std(64), max(64), energy_wmean(64)]` 추출 (`F9`와 동일 정의)
  3. `pt_cross` (`[N, K, 515]`): `F9` 버그 수정 정의 그대로 — (i) non-conditioning 중 `source_presence_logit > 0`인 기록의 정확한 LOO 평균 포인터(256), (ii) non-conditioning 기록만 `frame_offset` 순 정렬해 계산한 인접 프레임 포인터 평균(256; conditioning 기록은 `pt_case_mean` 사용), (iii) `has_other_pres` + non-conditioning LOO `pr_frac` + LOO `pr_mean` (3).
- **표준화 버퍼 (`P3`)**: `train` split에서 계산한 특징별 평균·표준편차(`pt_mu/sd`, `sp_mu/sd`, `cr_mu/sd`)를 `register_buffer`로 모델 `state_dict`에 저장해 `best.pt`만으로 자립 추론 가능하게 함(SGD 조건수 개선 → 닫힌해 Ridge 수준 수렴).
- **Conditioning 경로 (`is_conditioning=True`)**:
  $$\hat{y}_{\text{cond}} = b_{\text{cond}} + L_{\text{pt,c}}^{r=48}(\tilde{x}_{\text{pt}}) + L_{\text{sp,c}}^{r=32}(\tilde{x}_{\text{sp}}) + L_{\text{cr,c}}^{r=32}(\tilde{x}_{\text{cr}})$$
- **Non-conditioning 경로 (`is_conditioning=False`)**:
  1. Present 예측:
     $$\hat{y}_{\text{pres}} = b_{\text{pres}} + L_{\text{pt,p}}^{r=48}(\tilde{x}_{\text{pt}}) + L_{\text{sp,p}}^{r=32}(\tilde{x}_{\text{sp}}) + L_{\text{cr,p}}^{r=32}(\tilde{x}_{\text{cr}})$$
  2. 보정 소프트 존재 확률(`P2`): $\hat{p} = \sigma(\text{Linear}(5, 1)(g_{\text{meta}}))$ (초기화: `source_presence_logit` 가중치 `+1`, 나머지 `0`으로 시작해 초기부터 `sigmoid(presence_logit)`과 일치).
  3. 소프트 결합:
     $$\hat{y}_{\text{nc}} = \hat{p}\cdot \hat{y}_{\text{pres}} + (1-\hat{p})\cdot v_{\text{no\_obj}}$$
  *(여기서 $L_{\text{sp}}$, $L_{\text{cr}}$의 출력 행렬은 zero-init, $v_{\text{no\_obj}} \in \mathbb{R}^{256}$는 학습 가능 파라미터.)*
- **최종 출력**: `torch.where(is_conditioning[..., None], y_cond, y_nc)`.

### 3.4 규모·추론 자원 예상
- **총 파라미터 수**: 약 **3.35M** (Spatial 3.18M + Pointer 0.17M; fp32 약 13.4 MB).
- **추론 지연 및 GPU 메모리(`batch_size=1`, `K ≤ 16`)**: RTX 4080 SUPER 기준 case당 ~5 ms 미만, 추가 peak GPU 메모리 < 200 MB 예상.
- **학습 시간(`train` 전체 21,563 cases, GPU 1장, bf16 AMP)**: epoch당 ~2–3분, 10–12 epochs 기준 방향당 ~30분 이내(6방향 전체 ~3시간, `docs/05_constraints.md`의 방향당 1일 상한 대비 큰 여유).

---

## 4. 학습 방법 및 하이퍼파라미터 기본값·탐색 범위 (학습 전 고정)

- **학습 손실**: 기본값은 `sandbox.metric.loss_for_training` (record-averaged 정규화 MSE: `spatial / s_spatial^2 + pointer / s_pointer^2`).
- **최적화**: `AdamW` + linear warmup + cosine decay, `bfloat16` AMP(손실 및 표준화/게이팅 연산은 `float32`), gradient clipping `1.0`.
- **초기화 보강**:
  - `train` split 통계(또는 첫 pass)로 포인터 입력 표준화 버퍼(`mu`, `sd`)와 초기 바이어스(`b_cond`, `b_pres`, `v_no_obj`) 설정.
  - Pointer의 `sp_feat`/`pt_cross` 잔차 경로와 Spatial의 `S3` 출력 메타 이동은 zero-init.
- **브랜치별 파라미터 그룹 분리**: Spatial(3.18M 비선형 UNet)과 Pointer(0.17M 저랭크 선형)의 최적 학습률·가중치 감쇠가 다르므로(`F6`, `F7`, `F9`) 파라미터 그룹을 분리한다.

| 하이퍼파라미터 | 기본값 (Default) | 단계 3 탐색 범위 (한 번에 하나씩만 변경) |
|---|---|---|
| `batch_size` | `8` cases (~115 records) | `{8, 16}` |
| `epochs` (`mini_train` / `train`) | `8` (`mini`) / `10` (`full`) | `full`: `{8, 10, 15}` |
| `lr_spatial` | `1.5e-3` | `{1e-3, 1.5e-3, 2e-3}` |
| `wd_spatial` | `1e-2` | `{1e-3, 1e-2, 3e-2}` |
| `lr_pointer` | `3e-3` | `{1e-3, 3e-3, 1e-2}` |
| `wd_pointer_main` (`P3`) | `1e-2` | `{1e-3, 1e-2, 5e-2}` |
| `wd_pointer_resid` (`P4`, `P5`) | `1e-1` (고차원 잔차 과적합 억제, `F9`) | `{1e-2, 1e-1, 5e-1}` |
| `warmup_ratio` | `0.05` (최소 100 steps) | 고정 |
| `unet_channels` | `(64, 96, 144, 192)` | `(64, 96, 144, 192)` 기본; 잔차 probe 근거 시에만 확장 검토 |
| `pointer_rank` (`r_pt`, `r_aux`) | `(48, 32)` | `r_pt ∈ {32, 48, 256(full)}`, `r_aux ∈ {16, 32}` |

- **채택 규칙 (`docs/07_design_process.md`, `F1`)**:
  - `dev_select`에서만 모델·하이퍼파라미터를 비교한다(`dev_confirm`은 고정 후보당 1회만 확인).
  - 노이즈 기준선: `1σ = 0.0010` (`F1`), 채택 기준 = **`2σ (0.0020)` 이상 개선 + paired video bootstrap 95% CI가 0 미만**. 그 미만 차이는 무승부로 보고 더 단순한 쪽을 택한다.

---

## 5. 외부 J&F 추적 품질에 대한 가설 (`docs/04_evaluation.md`)

`state_loss`는 모든 valid 기록의 균등 MSE이지만, SAM2.1의 실제 추론(`third_party/sam2/sam2/modeling/sam2_base.py`)과 단계 1 진단(`F3`, `F4`, `F10`, `F14`)에 비추어 다음 네 부분이 switch 이후 J&F에 결정적일 것으로 가설을 세운다.

1. **Conditioning 기록의 정확도(특히 pointer)**: SAM2.1은 non-conditioning 기록은 6~15프레임 뒤 창에서 밀어내지만, **conditioning 기록은 비디오 끝까지 모든 프레임의 cross-attention에 남긴다**(`docs/02_state_format.md`). `tiny`(100%)와 `base_plus`(31.8%)에서 conditioning 포인터가 붕괴되므로(`F4`), 본 설계의 `P1 + P4 + P5`(`cond` 오차 49–56% 절감)가 장기 추적(특히 LVOS v2 같은 긴 비디오)의 정체성 유지에 핵심적이다.
2. **객체 가림/재등장 시 존재 게이팅(`P2`, `S3`)**: 불일치 프레임(2.8%)에서 `no_obj_ptr`과 활성 포인터를 잘못 출력하면 switch 직후 객체가 사라진 것으로 오판하거나 배경을 잡을 수 있다. `P2`의 보정된 소프트 게이팅(AUROC 0.994–0.997)과 `S3`의 출력단 메타 보정이 불확실한 가림 구간의 붕괴를 완화한다.
3. **전경 영역 고주파 보존(`S2`, `F14`)**: `F14`에서 spatial 오차가 전경(상위 20% 편차 에너지 픽셀)에 배경보다 26–33% 집중되어 있고, `large`가 `tiny`보다 고주파 비중이 높다(`F5`). `S2`의 64×64 전체 해상도 skip 연결이 객체 경계(contour accuracy F) 보존에 기여한다.
4. **MSE 출력 노름 수축(`F14`)의 잠재 리스크**: `F14`에서 MSE 모델의 출력 노름비가 spatial `0.91–0.95`, pointer `0.81–0.85`로 수축됨을 확인했다. Memory attention에서 key 노름이 작아지면 softmax가 완만해져(attention sharpness 저하) J&F가 state_loss 대비 덜 나올 수 있다. 우선 순수 state_loss로 기준 후보를 완성하고, 필요 시 단계 4 오차·잔차 검사에서 노름·코사인 특성을 함께 추적한다.

---

## 6. 참고 문헌 및 검색 기록

- **로컬 공식 코드베이스**: `third_party/sam2/sam2/modeling/sam2_base.py` (`_prepare_memory_conditioned_features`, `_encode_new_memory`, `_use_mask_as_output`), `memory_encoder.py`, `memory_attention.py`, `configs/sam2.1/*.yaml` (SAM2 upstream commit `2b90b9f`).
- **일반 공개 문헌 (표준 기법)**:
  - Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015 (다중스케일 skip-connection encoder-decoder 구조, `S2`).
  - He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016 (잔차 블록 및 skip 연결, `S1`, `S2`).
  - Perez et al., *FiLM: Visual Reasoning with a General Conditioning Layer*, AAAI 2018 (메타데이터 조건부 채널 변조 비교 및 출력단 가산 변조, `S3`).
  - Hoerl & Kennard, *Ridge Regression: Biased Estimation for Nonorthogonal Problems*, Technometrics 1970 (저랭크/불량조건 선형 매핑 규제, `P3`–`P5`).
- **웹 검색 기록**: 단계 1~2 동안 외부 웹 검색 미사용 (URL 없음).
