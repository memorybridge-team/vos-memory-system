# Stage 1 Data Findings (`train` split only)

All measurements were made inside the `train` split only (`dev`, `dev_select`, `dev_confirm`, `mini_dev` were never touched).
Inside `train` (3,543 videos, 21,563 cases, 308,669 records) we created video-disjoint analysis splits.

- Split script: `experiments/stage1_analysis/make_splits.py`
- Split summary (`experiments/stage1_analysis/splits/summary.json`):
  - `analysis_val`: 100 videos (LVOS v2 11, MOSEv2 89), 659 cases, 9,164 records (comparable in size to `dev_select`: 87 videos, 551 cases)
  - `analysis_train_50`: 50 videos, 262 cases, 3,792 records (strictly nested: `50 ⊂ 200 ⊂ 800 ⊂ all`)
  - `analysis_train_200`: 200 videos, 1,308 cases, 18,870 records
  - `analysis_train_250`: 250 videos (= all of `mini_train`, 0 videos shared with `analysis_val`), 1,574 cases, 22,686 records
  - `analysis_train_800`: 800 videos, 4,746 cases, 68,516 records
  - `analysis_train_all`: 3,443 videos, 20,904 cases, 299,505 records
- Uncertainty notation:
  - `(seed)`: sample standard deviation (ddof=1) over 3 training runs with seed ∈ {0, 1, 2} and otherwise identical settings.
  - `(vid)`: video-level cluster bootstrap (500–1,000 resamples) standard error, accounting for correlation between cases from the same video.
  - `(paired vid)`: paired cluster bootstrap over the same 100 `analysis_val` videos for the difference `loss(B) - loss(A)` (1,000 resamples), reported as SE and 95% confidence interval (`CI95`). Seed std alone ignores uncertainty about generalization to new videos, so model comparisons report both `(seed)` and `(paired vid)`.

---

## Question 1. Noise level

### F1. 3-seed training noise, independent-component 1σ, and video sampling error
- **Split**: train on `analysis_train_250` → evaluate on `analysis_val` (100 videos, 9,164 records)
- **Scripts**: `experiments/stage1_analysis/q1_joint_noise.py`, `experiments/stage1_analysis/q1_q3_spatial.py`, `experiments/stage1_analysis/q3_spatial_controlled.py`, `experiments/stage1_analysis/q1_q3_pointer.py`
- **Results**: `experiments/stage1_analysis/results/q1_joint_noise.json`, `q1_q3_spatial.json`, `q3_spatial_controlled.json`, `q1_q3_pointer.json`

| Model / direction | spatial (mean ± seed std) | pointer (mean ± seed std) | state_loss (mean ± seed std) | state_loss vid SE |
|---|---:|---:|---:|---:|
| `SimpleLinearJoint` (`tiny->large`) | 0.2797 ± 0.00005 | 0.3995 ± 0.00030 | 0.6792 ± 0.00030 | ±0.0426 |
| `ModerateNonlinearJoint` (`tiny->large`) | 0.1819 ± 0.00063 | 0.3927 ± 0.00083 | 0.5746 ± 0.00041 | ±0.0432 |
| `SimpleLinearJoint` (`base_plus->large`) | 0.2476 ± 0.00006 | 0.3855 ± 0.00029 | 0.6331 ± 0.00035 | ±0.0401 |
| `ModerateNonlinearJoint` (`base_plus->large`) | 0.1604 ± 0.00016 | 0.3751 ± 0.00059 | 0.5356 ± 0.00044 | ±0.0394 |
| Spatial-only `S2_linear_1x1` (`tiny->large`) | 0.2801 ± 0.00006 | — | — | ±0.0034 (sp) |
| Spatial-only `C0_S6_base` (`tiny->large`) | 0.1835 ± 0.00019 | — | — | ±0.0043 (sp) |
| Spatial-only `C1_S6_plus_meta` (`tiny->large`) | 0.1836 ± 0.00056 | — | — | ±0.0042 (sp) |
| Pointer-only `P2c_regime_linear` (`tiny->large`) | — | 0.3933 ± 0.00004 | — | ±0.0395 (pt) |
| Pointer-only `P4_mlp_small_meta` (`tiny->large`) | — | 0.4137 ± 0.00102 | — | ±0.0427 (pt) |
| Pointer-only `P5_mlp_deep_meta` (`tiny->large`) | — | 0.4767 ± 0.00156 | — | ±0.0489 (pt) |

- **Summary**:
  - For `ModerateNonlinearJoint` (`tiny->large`), the observed total `state_loss` seed std (`±0.00041`) is the result of the spatial (`±0.00063`) and pointer (`±0.00083`) errors happening to be negatively correlated (`r ≈ -0.9`) in an `n=3` sample. If the two components were independent, the expected std would be $\sqrt{0.00063^2 + 0.00083^2} = \mathbf{0.00104}$.
  - We therefore set the conservative **1σ noise baseline for Stage 3 decisions to `0.0010`** (2σ adoption threshold = `0.0020`; for a pointer-only nonlinear model, 1σ ≈ `0.0010–0.0016`).
  - The absolute sampling error from the 100-video sample itself (`vid SE`) is spatial `±0.003–0.005` and pointer `±0.037–0.049`, i.e. between-video variance of pointer is about 10× that of spatial. All main comparisons additionally report the **paired video bootstrap SE** (including `CI95`) on the same videos.

---

## Question 2. Where is the error?

### F2. Error breakdown of the baselines (`copy`, `target_mean`) by direction and subgroup
- **Split**: `analysis_train_250` (250 videos, 1,574 cases, 22,686 records)
- **Script**: `experiments/stage1_analysis/q2_error_breakdown.py`
- **Results**: `experiments/stage1_analysis/results/q2_error_breakdown.json`

All six directions (`all`) baselines (`target_mean` uses the full-`train` mean from `data/stats.json`):

| Direction | `copy` state_loss (sp / pt) | `target_mean` state_loss (sp / pt) |
|---|---:|---:|
| `tiny->small` | 3.8135 ± 0.0733 (1.8203 / 1.9932) | 1.3088 ± 0.0136 (0.7183 / 0.5904) |
| `tiny->base_plus` | 4.6430 ± 0.0985 (2.3927 / 2.2503) | 1.3752 ± 0.0232 (0.7739 / 0.6013) |
| `tiny->large` | 4.1560 ± 0.1160 (1.3439 / 2.8121) | 1.4866 ± 0.0203 (0.7601 / 0.7265) |
| `small->base_plus` | 4.7593 ± 0.0822 (2.5855 / 2.1738) | 1.3752 ± 0.0232 (0.7739 / 0.6013) |
| `small->large` | 4.3655 ± 0.1038 (1.5311 / 2.8344) | 1.4866 ± 0.0203 (0.7601 / 0.7265) |
| `base_plus->large` | 3.6047 ± 0.1009 (1.2803 / 2.3244) | 1.4866 ± 0.0203 (0.7601 / 0.7265) |

`tiny->large` detailed breakdown (`target_mean` / `copy`, all ± vid SE):

| Baseline / group | Records (share) | `target_mean` sp | `target_mean` pt | `target_mean` tot | `copy` tot (sp / pt) |
|---|---:|---:|---:|---:|---:|
| `all` | 22,686 (100%) | 0.7601 ± 0.0066 | 0.7265 ± 0.0187 | 1.4866 ± 0.0203 | 4.1560 ± 0.1160 (1.3439 / 2.8121) |
| `conditioning` | 1,574 (6.9%) | 0.7568 ± 0.0073 | 0.7215 ± 0.0046 | 1.4783 ± 0.0097 | 2.0409 ± 0.0075 (1.3343 / 0.7066) |
| `nonconditioning` | 21,112 (93.1%) | 0.7604 ± 0.0066 | 0.7269 ± 0.0202 | 1.4872 ± 0.0215 | 4.3137 ± 0.1248 (1.3446 / 2.9691) |
| `spatial_used` | 10,958 (48.3%) | 0.7610 ± 0.0066 | 0.7313 ± 0.0184 | 1.4923 ± 0.0201 | 4.0197 ± 0.1063 (1.3438 / 2.6759) |
| `spatial_unused` | 11,728 (51.7%) | 0.7593 ± 0.0067 | 0.7220 ± 0.0205 | 1.4813 ± 0.0219 | 4.2832 ± 0.1207 (1.3439 / 2.9393) |
| `source_present` | 18,444 (81.3%) | 0.7623 ± 0.0077 | 0.7851 ± 0.0178 | 1.5473 ± 0.0198 | 4.7210 ± 0.0460 (1.3335 / 3.3875) |
| `source_absent` | 4,242 (18.7%) | 0.7507 ± 0.0073 | 0.4720 ± 0.0216 | 1.2226 ± 0.0222 | 1.6990 ± 0.0344 (1.3887 / 0.3103) |
| `noncond_offset_0` | 1,574 (6.9%) | 0.7616 ± 0.0064 | 0.7069 ± 0.0226 | 1.4685 ± 0.0238 | 4.2785 ± 0.1242 |
| `noncond_offset_1_5` | 7,810 (34.4%) | 0.7617 ± 0.0066 | 0.7383 ± 0.0220 | 1.4999 ± 0.0234 | 4.3664 ± 0.1246 |
| `noncond_offset_6_15` | 11,728 (51.7%) | 0.7593 ± 0.0067 | 0.7220 ± 0.0205 | 1.4813 ± 0.0219 | 4.2832 ± 0.1207 |
| `K_5_7` | 577 (2.5%) | 0.7897 ± 0.0191 | 0.9023 ± 0.0521 | 1.6920 ± 0.0578 | 4.4204 ± 0.1733 |
| `K_8_11` | 1,785 (7.9%) | 0.7724 ± 0.0125 | 0.7518 ± 0.0318 | 1.5242 ± 0.0331 | 4.3051 ± 0.0839 |
| `K_12_15` | 2,900 (12.8%) | 0.7546 ± 0.0113 | 0.6775 ± 0.0272 | 1.4321 ± 0.0272 | 4.1119 ± 0.1991 |
| `K_16` | 17,424 (76.8%) | 0.7588 ± 0.0071 | 0.7262 ± 0.0199 | 1.4850 ± 0.0224 | 4.1393 ± 0.1180 |
| `MOSEv2` | 20,862 (92.0%) | 0.7580 ± 0.0071 | 0.7250 ± 0.0195 | 1.4830 ± 0.0214 | 4.1322 ± 0.1258 |
| `LVOS v2` | 1,824 (8.0%) | 0.7840 ± 0.0157 | 0.7440 ± 0.0408 | 1.5280 ± 0.0398 | 4.4282 ± 0.0800 |

- **Summary**:
  - The `target_mean` error is split almost evenly between spatial (51.1%) and pointer (48.9%).
  - Differences between `spatial_used` and `spatial_unused`, across `frame_offset` bins (0 / 1-5 / 6-15), and between `MOSEv2` and `LVOS v2` are small (within 1–1.5 SE).
  - In contrast, `source_present` (81.3%) vs `source_absent` (18.7%), and `conditioning` vs `nonconditioning`, have very different pointer structure (F3, F4).

### F3. Agreement of object presence (`presence_logit > 0`), constancy of `no_obj_ptr`, and concentration of error on disagreement records
- **Split**: `analysis_train_250` (250 videos, 22,686 records) and `analysis_val` (9,164 records)
- **Scripts**: `experiments/stage1_analysis/q2_error_breakdown.py`, `q2b_regime_structure.py`, `q4_q5_q6_pointer_fixed.py`, `q3_spatial_controlled.py`
- **Results**: `q2_error_breakdown.json`, `q2b_regime_structure.json`, `q4_q5_q6_pointer_fixed.json`, `q3_spatial_controlled.json`
- **Measurements**:
  1. **In all four models, when `presence_logit <= 0` (18.7%–19.4% of records), the `pointer` has variance exactly `0.000000` (`max_std = 0.000000`), i.e. it is a single constant vector (`no_obj_ptr`).**
  2. Across all six directions, source and target agree on presence (`presence > 0`) for **97.30%–97.83%** of records (**97.10%–97.66%** for non-conditioning records).
     - `tiny->large`: `s1_t1` 79.8%, `s0_t0` 17.9%, `s1_t0` 1.5%, `s0_t1` 0.8%.
  3. **Large error is concentrated on presence disagreement (2.3%–3.0% of records)**:
     - On `tiny->large` `analysis_val` with `B1_pt_meta`, `pres_s0_t1` (117 records, 1.28%) has error `1.9553` and `pres_s1_t0` (140 records, 1.53%) has error `0.9483`. **Only 2.8% of records (the disagreements) account for about `0.0395` (10.3%) of the total pointer loss (`0.3832`).**
     - For spatial (`C0_S6_base`), the error on presence-disagreement records (`tiny->large` `0.2361`, `base_plus->large` `0.2236`, `small->large` `0.2152`, `tiny->small` `0.1622`) is **`+0.047–+0.067` higher** than on agreement records (`0.1822`, `0.1612`, `0.1684`, `0.0956`). (This is consistent in size with the mean shift from `no_obj_embed_spatial` in F3/F5, `0.0496–0.0692`.)

### F4. Separation of conditioning vs non-conditioning pointer regimes, and collapse of conditioning pointers in `tiny`/`base_plus`
- **Split**: `analysis_train_250` (250 videos, 1,574 conditioning / 21,112 nonconditioning records)
- **Script**: `experiments/stage1_analysis/q2b_regime_structure.py`
- **Results**: `experiments/stage1_analysis/results/q2b_regime_structure.json`

| Model | Share of `cond` exactly equal to `no_obj_ptr` | `cond` within-variance (/s²) | `nc_pres` within-variance (/s²) | `nc_abs` within-variance (/s²) | Mean shift `cond` vs `nc_pres` (/s²) | Mean shift `cond` vs `nc_abs` (/s²) |
|---|---:|---:|---:|---:|---:|---:|
| `tiny` | **1.0000 (100%)** | **0.0000** | 0.4563 | 0.000000 | 0.987 | **0.000** |
| `small` | 0.0172 (1.7%) | 0.0155 | 0.5034 | 0.000000 | 1.459 | 0.781 |
| `base_plus` | **0.3183 (31.8%)** | 0.1039 | 0.5595 | 0.000000 | 1.084 | 0.221 |
| `large` | **0.0000 (0.0%)** | 0.0541 | 0.7608 | 0.000000 | 0.961 | 0.680 |

- **Summary**:
  - In all four models, the mean `conditioning` pointer and the mean `noncond_present` pointer are separated by **0.96–1.46** in normalized MSE, and the `conditioning` within-variance (0.000–0.104) is **5.4–32.5× (infinite for `tiny`, which is 0)** smaller than `noncond_present` (0.456–0.761).
  - **100% (1,574/1,574) of `tiny`'s conditioning pointers are the single constant vector identical to `tiny`'s `no_obj_ptr`.** For `base_plus`, 31.8% are identical to `no_obj_ptr`. For `large` it is 0.0%.
  - So for `tiny->*` and part of `base_plus->*`, the `source_pointer` of a conditioning record alone carries no object-specific information about the target pointer.

### F5. Low-rank structure of channels/dimensions, spatial position bias, and frequency content
- **Split**: `analysis_train_250` (250 videos, 22,686 records)
- **Script**: `experiments/stage1_analysis/q2_error_breakdown.py`
- **Results**: `experiments/stage1_analysis/results/q2_error_breakdown.json`
- **Measurements**:
  1. **Extremely low-rank pointer**: the effective (entropy) rank of the 256-dim `pointer` covariance is only `tiny` 7.89, `small` 9.20, `base_plus` 7.36, `large` 10.12. The top 16 principal components explain **98.7%–99.5%** of the variance and the top 32 explain **99.9%**.
  2. **Medium-rank spatial**: the effective rank of the 64-channel `spatial` covariance is `tiny` 25.00, `small` 27.15, `base_plus` 25.87, `large` 31.16 (top 32 PCs explain 95.7%–98.9%, top 48 PCs 100.0%). Per-channel variance for `large`: min 0.287 / median 0.756 / max 1.511 (top 8 channels 20.0%, top 16 channels 35.6%).
  3. **Spatial position bias**: the spatial variance of the per-position channel mean over the `(64, 64)` grid (`spatial_pos_mean_var_norm`) is **0.0289–0.0363** (about 4%–5% of total spatial variance). The variance in the 4px border (0.7215, `large`) is lower than in the interior (0.7719), and `copy` error is also lower at the border (1.214) than in the interior (1.384).
  4. **Spatial frequency / autocorrelation**: `large` has more high-frequency energy than `tiny` (`r∈[16,32)`: 25.1% vs 21.0%; `r∈[32,64)`: 5.8% vs 2.5%) and lower lag-1 spatial autocorrelation (0.636 vs 0.724; lags 2/4/8/16 for `large`: 0.485 / 0.338 / 0.230 / 0.149). Note: the global position bias was not removed and the numerator/denominator treat border vs interior asymmetrically, so values at large lags may be slightly biased upward.

---

## Question 3. Function complexity ladder and single-variable controlled ablations

### F6. Spatial complexity ladder (`analysis_train_250` → `analysis_val`) and controlled experiments
- **Split**: `analysis_train_250` (250 videos) → `analysis_val` (100 videos)
- **Scripts**: `experiments/stage1_analysis/q1_q3_spatial.py`, `q7_scaling_clean.py` (closed-form linear baselines), `q3_spatial_controlled.py` (single-variable controlled ablations and 4-direction check)
- **Results**: `q1_q3_spatial.json`, `q7_scaling_clean.json`, `q3_spatial_controlled.json`

#### (a) `tiny->large` ladder (closed-form linear baselines + neural rungs; `S1–S9` trained 8 epochs; `target_mean` on `analysis_val` = `0.7482`)

| Rung | Params | val sp (± vid SE) | seed std | Note (train measurement) |
|---|---:|---:|---:|---|
| `S1_channel_affine` (SGD) | 128 | 0.7285 ± 0.0091 | — | running tr=0.7391 |
| **`exact_1x1` (closed-form ridge)** | 4,160 | **0.2614** (±0.0031) | — | SGD `S2` (0.2801) was +0.0187 under-converged |
| **`exact_1x1_pos` (closed-form + position bias)** | 266,304 | **0.2466** (±0.0039) | — | pure position-bias gain **-0.0147** |
| **`exact_3x3` (closed-form ridge)** | 36,928 | **0.2278** (±0.0029) | — | -0.0065 better than SGD `S3` (0.2343) |
| `S4_linear_7x7` (SGD) | 200,768 | 0.2231 ± 0.0033 | — | running tr=0.2233 |
| `S5_mlp_1x1_nl` (SGD) | 66,048 | 0.2444 ± 0.0037 | — | -0.0170 vs exact `1x1` |
| `C0_S6_base` (3×3 ResNet, RF 15×15) | 565,152 | 0.1835 ± 0.0043 | ±0.00019 (3 seeds) | `eval()` tr_ev=0.1801 (50 videos) |
| `S7_conv_7x7_dw_nl` (4-block ConvNeXt, RF 25×25) | 333,792 | 0.1814 ± 0.0044 | — | depth/expansion/lr changed together (1 seed) |
| `C5_unet_base` (global UNet) | 3,177,696 | **0.1810 ± 0.0048** | — | `eval()` tr_ev=0.1641 (50 videos) |

*(Note: `S6_conv_3x3_nl` is `in_conv` (1 layer) + 3 `ResBlock3x3` (2 layers each) = 7 stride-1 3×3 conv layers, so its receptive field is **15×15**. The 3-seed mean of `S6` in `q1_q3_spatial.py` was `0.1836±0.00061`; the `seed0` `cond`/`nc` values were `0.1787`/`0.1847`.)*

#### (b) Single-variable controlled ablations and 4-direction check (`q3_spatial_controlled.py`, paired bootstrap `Δ` vs `C0_S6_base`)

| Direction | Model | Params | `tr_ev` (50 videos) | `val` sp (± vid SE) | paired Δ vs C0 (± SE, CI95) | `agree` / `disagree` sp |
|---|---|---:|---:|---:|---:|---:|
| `tiny->large` | `C0_S6_base` (3 seeds) | 565,152 | 0.1801 | 0.1835 ± 0.0043 | reference (seed ±0.00019) | 0.1822 / 0.2361 |
| `tiny->large` | `C1_S6_plus_meta` (3 seeds) | 568,608 | 0.1802 | 0.1836 ± 0.0042 | `+0.00010±0.00009` [-8e-5, +2.6e-4] | 0.1823 / **0.2317** |
| `tiny->large` | `C2_S6_plus_coords` | 566,880 | 0.1804 | 0.1840 ± 0.0041 | `+0.00046±0.00017` [+1.4e-4, +8.2e-4] | 0.1825 / 0.2367 |
| `tiny->large` | `C3_S6_meta_coords` | 570,336 | 0.1791 | 0.1826 ± 0.0043 | **`-0.00094±0.00015`** [-0.00122, -0.00065] | 0.1812 / **0.2310** |
| `tiny->large` | `C4_S6_7x7_dw_ctrl` | 196,800 | 0.1956 | 0.1961 ± 0.0042 | `+0.01256±0.00016` (vs C1 +0.01246) | 0.1947 / 0.2439 |
| `tiny->large` | `C5_unet_base` | 3,177,696 | 0.1641 | 0.1810 ± 0.0048 | **`-0.00255±0.00081`** [-0.00410, -0.00101] | 0.1795 / 0.2313 |
| `tiny->large` | `C6_unet_plus_meta` | 3,187,296 | 0.1658 | 0.1821 ± 0.0047 | `-0.00138±0.00070` (vs C5 +0.00116) | 0.1808 / **0.2288** |
| `base_plus->large` | `C0_S6_base` | 565,152 | 0.1621 | 0.1622 ± 0.0036 | reference | 0.1612 / 0.2236 |
| `base_plus->large` | `C1_S6_plus_meta` | 568,608 | 0.1619 | 0.1621 ± 0.0036 | `-0.00012±0.00009` [-3.1e-4, +6e-5] | 0.1612 / **0.2191** |
| `base_plus->large` | `C4_S6_7x7_dw_ctrl` | 196,800 | 0.1756 | 0.1736 ± 0.0036 | `+0.01134±0.00017` (vs C1 +0.01146) | 0.1726 / 0.2318 |
| `base_plus->large` | `C6_unet_plus_meta` | 3,187,296 | 0.1488 | **0.1590 ± 0.0042** | **`-0.00327±0.00077`** [-0.00484, -0.00175] | 0.1581 / **0.2130** |
| `small->large` | `C0_S6_base` | 565,152 | 0.1687 | 0.1697 ± 0.0036 | reference | 0.1684 / 0.2152 |
| `small->large` | `C1_S6_plus_meta` | 568,608 | 0.1679 | 0.1691 ± 0.0036 | **`-0.00062±0.00011`** [-0.00084, -0.00041] | 0.1679 / **0.2099** |
| `small->large` | `C4_S6_7x7_dw_ctrl` | 196,800 | 0.1817 | 0.1806 ± 0.0036 | `+0.01089±0.00023` (vs C1 +0.01151) | 0.1794 / 0.2217 |
| `small->large` | `C6_unet_plus_meta` | 3,187,296 | 0.1546 | **0.1674 ± 0.0043** | **`-0.00225±0.00081`** [-0.00386, -0.00069] | 0.1663 / **0.2069** |
| `tiny->small` | `C0_S6_base` | 565,152 | 0.0979 | 0.0968 ± 0.0025 | reference | 0.0956 / 0.1622 |
| `tiny->small` | `C1_S6_plus_meta` | 568,608 | 0.0975 | 0.0965 ± 0.0025 | **`-0.00022±0.00005`** [-0.00033, -0.00011] | 0.0954 / **0.1581** |
| `tiny->small` | `C4_S6_7x7_dw_ctrl` | 196,800 | 0.1039 | 0.1016 ± 0.0024 | `+0.00481±0.00017` (vs C1 +0.00503) | 0.1005 / 0.1626 |
| `tiny->small` | `C6_unet_plus_meta` | 3,187,296 | 0.0893 | **0.0954 ± 0.0027** | **`-0.00139±0.00034`** [-0.00206, -0.00077] | 0.0943 / **0.1552** |

- **Summary**:
  1. **Channel mixing (`S1 -> exact_1x1`)** (-0.4671), **position bias (`exact_1x1 -> exact_1x1_pos`)** (-0.0147), **local neighborhood (`exact_1x1 -> exact_3x3`)** (-0.0336), and **nonlinearity (`exact_1x1 -> S5` / `exact_3x3 -> C0_S6`)** (-0.0170 / -0.0443) are all genuine structural gains (not artifacts of under-convergence).
  2. **Precise effect of `meta` FiLM**: in the controlled 3-seed comparison under identical settings (`C0` vs `C1`), the overall mean difference is small, `-0.00062 to +0.00010` depending on direction, but **in all 4 directions it consistently lowers the error on presence-disagreement (`pres_disagree`) records by `-0.0041 to -0.0053`.** In addition, `C3_S6_meta_coords` improved `tiny->large` by `-0.00094 ± 0.00015` (`p_better=1.000`).
  3. **Dense 3×3 vs 7×7 depthwise (`C1` vs `C4`)**: with depth, width and learning rate controlled, dense 3×3 (`C1`, 569K) beats 7×7 DW (`C4`, 197K) by a wide margin in all 4 directions, `-0.0050 to -0.0125` (the earlier `S7` result of `0.1814` came from its 4-block depth, 4× expansion and LayerScale, not the kernel).
  4. **Global multi-scale `UNet` (`C5`/`C6`)**: even at `N=250`, it significantly beats `C0` in all 4 directions under paired bootstrap (`-0.0014 to -0.0033`, `p_better=0.978–1.000`). However, overfitting relative to `tr_ev` remains (`0.1641` vs `0.1810`), and the gap widens at `N=800–3443` (F13).
  5. **Representation gap vs mask drift**: in `S8`, the spatial error difference between `conditioning` (`0.1768`/`0.1563`) and `nonconditioning` (`0.1816`/`0.1590`) is `0.0026–0.0049`, so ~97% of the residual error comes from the representation gap.

### F7. Pointer complexity ladder (`analysis_train_250` → `analysis_val`, 40 epochs, 3 seeds)
- **Split**: `analysis_train_250` (250 videos) → `analysis_val` (100 videos)
- **Script**: `experiments/stage1_analysis/q1_q3_pointer.py`
- **Results**: `experiments/stage1_analysis/results/q1_q3_pointer.json`

| Rung | Params | `tiny->large` tr | `tiny->large` val (± seed std) | `tiny->large` `cond` / `abs` (seed0) | `base_plus->large` val (± seed std) | `base_plus->large` `cond` / `abs` (seed0) |
|---|---:|---:|---:|---:|---:|---:|
| `P0_target_mean` | 0 | 0.7254 | 0.7001 (±0.0298 vid) | 0.7179 / 0.4999 | 0.7001 (±0.0298 vid) | 0.7179 / 0.4587 |
| `P1_dim_affine` | 512 | 0.6772 | 0.6503 ± 0.00002 | 0.5685 / 0.3615 | 0.6503 ± 0.00002 | 0.5638 / 0.3340 |
| `P2_linear` (SGD) | 65,792 | 0.4414 | 0.4363 ± 0.00012 | 0.3958 / 0.1836 | 0.4011 ± 0.00006 | 0.2017 / 0.0766 |
| `P2b_linear_meta` | 67,072 | 0.4049 | 0.3986 ± 0.00013 | **0.0473** / 0.1394 | 0.3827 ± 0.00001 | **0.0475** / 0.0824 |
| `P2c_regime_linear` (SGD) | 201,216 | 0.4011 | 0.3933 ± 0.00004 | **0.0469 / 0.1202** | 0.3767 ± 0.00006 | **0.0461 / 0.0625** |
| **`B1_pt_meta` (closed-form CV ridge)** | ~201,984 | 0.3768 | **0.3832 ± 0.0389 (vid)** | **0.0467 / 0.1189** | **0.3718 ± 0.0370 (vid)** | **0.0442 / 0.0620** |
| `P3_mlp_small_nometa` | 525,568 | 0.3300 | 0.4581 ± 0.00122 | 0.3963 / 0.1834 | 0.4043 ± 0.00058 | 0.2009 / 0.0767 |
| `P4_mlp_small_meta` | 528,128 | 0.2935 | 0.4137 ± 0.00102 | 0.0471 / 0.1200 | 0.3812 ± 0.00094 | 0.0471 / 0.0625 |
| `P5_mlp_deep_meta` | 2,176,000 | 0.1926 | 0.4767 ± 0.00156 | 0.0471 / 0.1176 | 0.4318 ± 0.00095 | 0.0474 / 0.0619 |

- **Summary**:
  1. Adding metadata (`is_conditioning`, `presence_logit`) (`P2 -> P2b`) drops the `conditioning` error 8.4× (`0.3958 -> 0.0473`) / 4.2× (`0.2017 -> 0.0475`).
  2. Separate linear maps per regime (`P2b -> P2c`) further reduce the `source_absent` error (`0.1394 -> 0.1202`, `0.0824 -> 0.0625`).
  3. The SGD regime-linear model (`P2c`, `0.3933`) was under-converged by `+0.0101` relative to the closed-form regime ridge (`B1_pt_meta`, `0.3832`).
  4. `P3–P5` were trained for 40 epochs without a linear skip or LayerNorm and overfit; `ModerateNonlinearJoint`, which does have a linear skip and LayerNorm, also did not beat the closed-form regime linear `B1_pt_meta` at `N=3443` (F13).

---

## Question 4. Dependence between records & Question 5. Relationship between spatial and pointer

### F8. Cross-record dependence (Q4b) and pointer information (Q5b) for spatial prediction
- **Split**: `analysis_train_250` (250 videos) → `analysis_val` (100 videos)
- **Script**: `experiments/stage1_analysis/q4_q5_record_and_cross.py`
- **Results**: `experiments/stage1_analysis/results/q4_q5_record_and_cross.json`

| Probe (target = `target_spatial`) | Params | `tiny->large` tr (running) | `tiny->large` val (± vid SE) | `base_plus->large` tr (running) | `base_plus->large` val (± vid SE) |
|---|---:|---:|---:|---:|---:|
| `Q5b_sp_from_pt_const` (pointer only, constant map) | 429,632 | 0.7484 | 0.7374 ± 0.0117 | 0.7489 | 0.7373 ± 0.0115 |
| `Q5b_sp_from_pt_8x8` (pointer only, 8×8 map) | 2,498,048 | 0.7270 | 0.7233 ± 0.0119 | 0.7295 | 0.7234 ± 0.0117 |
| `Q4b_sp_single` (single-record spatial + meta) | 640,224 | 0.1776 | **0.1831 ± 0.0043** | 0.1586 | 0.1628 ± 0.0036 |
| `Q5b_sp_plus_ptr` (+ `source_pointer` FiLM) | 672,992 | 0.1781 | 0.1842 ± 0.0042 (+0.0011) | 0.1576 | 0.1622 ± 0.0036 (-0.0006) |
| `Q4b_sp_cross_global` (+ global Transformer FiLM over K records) | 1,284,960 | 0.1747 | 0.1833 ± 0.0044 (+0.0002) | 0.1571 | 0.1622 ± 0.0038 (-0.0006) |
| `Q4b_sp_cross_spatial` (+ cond concat + 16×16 temporal self-attn) | 908,352 | 0.1766 | 0.1836 ± 0.0043 (+0.0005) | 0.1558 | 0.1612 ± 0.0037 (-0.0016) |

- **Summary**:
  - `source_pointer` alone explains only ~3.3% of the `target_spatial` variance (`0.7482` → `0.7233`), and adding `source_pointer` to the spatial model gives roughly zero gain (`+0.0011` / `-0.0006`).
  - Simple global context (`cross_global`) gives no gain or noise-level changes in both directions (`+0.0002` / `-0.0006`).
  - `cross_spatial` (a naive implementation without spatial alignment or temporal position encoding, 1 seed) had no effect on `tiny->large` (`+0.0005`) but gave `-0.0016` on `base_plus->large` (no control for the +42% parameter increase, and no multi-seed or paired bootstrap measurement).

### F9. Cross-record dependence (Q4a) and spatial information (Q5a) for pointer prediction — bug-fixed two-stage residual ridge (4 directions)
- **Split**: `analysis_train_250` (5-fold video CV, standardization inside each fold) → `analysis_val` (100 videos)
- **Script**: `experiments/stage1_analysis/q4_q5_q6_pointer_fixed.py` (conditioning records excluded from `nbr_pt`; `pr_frac`/`pr_mean`/`case_sp_mean` fully leave-one-out; two-stage residual ridge with an independent $\lambda$ per feature block)
- **Results**: `experiments/stage1_analysis/results/q4_q5_q6_pointer_fixed.json`

| Direction | Model | `all` (± vid SE) | `cond` / `nc_pres` / `nc_abs` | paired Δ vs `B1` (`all`: ± SE, CI95) | paired Δ `cond` / `nc_pres` |
|---|---|---:|---:|---:|---:|
| `tiny->large` | `B0_pt_only` | 0.3922 ± 0.0398 | 0.0474 / 0.5077 / 0.1351 | `+0.0090±0.0021` [+0.0052, +0.0134] | `+0.0008` / `+0.0076` |
| `tiny->large` | `B1_pt_meta` | 0.3832 ± 0.0389 | 0.0467 / 0.5001 / 0.1189 | reference | reference |
| `tiny->large` | `B2_sp_only_meta` | 0.4548 ± 0.0442 | **0.0196** / 0.5992 / 0.1346 | — | — |
| `tiny->large` | `B3_B1_plus_resid_sp` | 0.3804 ± 0.0387 | **0.0204** / 0.4988 / 0.1191 | **`-0.0028±0.0004`** [-0.0037, -0.0020] | **`-0.0263±0.0034`** / **`-0.0013±0.0004`** |
| `tiny->large` | `B4_B1_plus_resid_pt_cross` | 0.3803 ± 0.0386 | 0.0272 / 0.4988 / 0.1163 | **`-0.0029±0.0006`** [-0.0043, -0.0017] | **`-0.0195±0.0038`** / **`-0.0013±0.0005`** |
| `tiny->large` | `B5_B1_plus_resid_all` | **0.3787 ± 0.0385** | **0.0193 / 0.4970** / 0.1175 | **`-0.0045±0.0008`** [-0.0062, -0.0031] | **`-0.0273±0.0036`** / **`-0.0031±0.0009`** |
| `base_plus->large` | `B1_pt_meta` | 0.3718 ± 0.0370 | 0.0442 / 0.5009 / 0.0620 | reference | reference |
| `base_plus->large` | `B3_B1_plus_resid_sp` | **0.3647 ± 0.0364** | **0.0207 / 0.4933** / 0.0618 | **`-0.0071±0.0013`** [-0.0101, -0.0047] | **`-0.0235±0.0030`** / **`-0.0076±0.0017`** |
| `base_plus->large` | `B4_B1_plus_resid_pt_cross` | 0.3694 ± 0.0369 | 0.0276 / 0.4992 / 0.0621 | **`-0.0024±0.0005`** [-0.0033, -0.0015] | **`-0.0166±0.0028`** / **`-0.0017±0.0006`** |
| `base_plus->large` | `B5_B1_plus_resid_all` | 0.3668 ± 0.0367 | **0.0203** / 0.4964 / 0.0617 | **`-0.0050±0.0009`** [-0.0069, -0.0035] | **`-0.0239±0.0031`** / **`-0.0045±0.0010`** |
| `small->large` | `B1_pt_meta` | 0.3649 ± 0.0359 | 0.0503 / 0.4741 / 0.1122 | reference | reference |
| `small->large` | `B3_B1_plus_resid_sp` | **0.3606 ± 0.0355** | **0.0255 / 0.4704** / 0.1124 | **`-0.0044±0.0011`** [-0.0067, -0.0025] | **`-0.0248±0.0039`** / **`-0.0037±0.0013`** |
| `small->large` | `B4_B1_plus_resid_pt_cross` | 0.3624 ± 0.0356 | 0.0352 / 0.4722 / 0.1119 | **`-0.0025±0.0006`** [-0.0037, -0.0015] | **`-0.0151±0.0037`** / **`-0.0020±0.0005`** |
| `small->large` | `B5_B1_plus_resid_all` | **0.3606 ± 0.0355** | **0.0255** / 0.4706 / 0.1120 | **`-0.0043±0.0008`** [-0.0061, -0.0029] | **`-0.0248±0.0041`** / **`-0.0035±0.0009`** |
| `tiny->small` | `B1_pt_meta` | 0.2543 ± 0.0268 | 0.0023 / 0.3300 / 0.0943 | reference | reference |
| `tiny->small` | `B3_B1_plus_resid_sp` | 0.2536 ± 0.0267 | 0.0025 / 0.3287 / 0.0951 | **`-0.0008±0.0002`** [-0.0012, -0.0003] | `+0.0002±0.0003` / **`-0.0013±0.0003`** |
| `tiny->small` | `B4_B1_plus_resid_pt_cross` | 0.2535 ± 0.0267 | 0.0023 / 0.3289 / 0.0939 | **`-0.0009±0.0002`** [-0.0012, -0.0005] | `+0.0000` / **`-0.0011±0.0002`** |
| `tiny->small` | `B5_B1_plus_resid_all` | **0.2520 ± 0.0266** | 0.0023 / **0.3268** / 0.0941 | **`-0.0023±0.0005`** [-0.0032, -0.0014] | `-0.0000` / **`-0.0032±0.0007`** |

- **Summary**:
  1. **After removing the single isotropic-$\lambda$ defect, the `source_spatial -> target_pointer` gain is confirmed in all 4 directions**: `B3` gives `tiny->large` `-0.0028±0.0004`, `base_plus->large` `-0.0071±0.0013`, `small->large` `-0.0044±0.0011`, `tiny->small` `-0.0008±0.0002`, all with `CI95` strictly below 0.
  2. Even for `small->large`, where conditioning-pointer collapse is almost absent (1.7%), `source_spatial` reduced the `conditioning` error **`0.0503 -> 0.0255` (-49.3%)** and the `nc_pres` error **`0.4741 -> 0.4704` (-0.0037)**. In `tiny->small`, the conditioning variance of `small` itself is tiny (`0.0155`, F4), so `cond` is already at `0.0023`, and `nc_pres` improves by `-0.0013`.
  3. **Cross-record pointer context (`B4`)** also improves all 4 directions consistently with `CI95` below 0 (`-0.0009 to -0.0029`; significant gains in both `cond` and `nc_pres`).

### F10. Predictability of presence disagreement (`P(target_present | source)`) and gain from soft gating with `no_obj_ptr`
- **Split**: `analysis_train_250` → `analysis_val` (non-conditioning records)
- **Script**: `experiments/stage1_analysis/q4_q5_q6_pointer_fixed.py`
- **Results**: `experiments/stage1_analysis/results/q4_q5_q6_pointer_fixed.json`

| Direction | `P_from_logit` AUROC / Brier / Acc | `P_from_all` AUROC / Brier | `P_from_logit` soft-gate Δ vs `B4` (± vid SE) | Oracle gating upper bound Δ vs `B4` (loss) |
|---|---:|---:|---:|---:|
| `tiny->large` | **0.9936** / **0.0233** / 0.9693 | 0.9882 / 0.0260 | **`-0.0046 ± 0.0022`** (CI95 [-0.0091, -0.0005]) | `-0.0318 ± 0.0077` (0.3485) |
| `base_plus->large` | **0.9945** / **0.0165** / 0.9818 | 0.9873 / 0.0171 | **`-0.0057 ± 0.0022`** (CI95 [-0.0102, -0.0014]) | `-0.0255 ± 0.0066` (0.3439) |
| `small->large` | **0.9939** / **0.0230** / 0.9703 | 0.9894 / 0.0258 | **`-0.0050 ± 0.0018`** (CI95 [-0.0087, -0.0015]) | `-0.0354 ± 0.0078` (0.3269) |
| `tiny->small` | **0.9974** / **0.0148** / 0.9806 | 0.9952 / 0.0186 | **`-0.0026 ± 0.0010`** (CI95 [-0.0046, -0.0007]) | `-0.0225 ± 0.0054` (0.2310) |

- **Summary**:
  - The calibrated probability $\hat{p} = P(\text{target\_present} \mid \text{source})$ based on `source_presence_logit` (and metadata) is very well calibrated: **AUROC 0.9936–0.9974**, Brier `0.0148–0.0233` (adding high-dimensional `s_pt`/`sp_feat` actually worsens Brier).
  - Using soft gating $\hat{p} \cdot \hat{y}_{\text{pres}} + (1-\hat{p}) \cdot \text{no\_obj\_ptr}$ instead of the hard threshold (`presence_logit > 0`) gives a further **`-0.0026 to -0.0057` improvement over `B4` in all 4 directions**, with all `CI95` below 0. (The theoretical upper bound when the true target presence is known is `-0.0225 to -0.0354`.)

---

## Question 6. Structure across directions

### F11. Linear translation performance for 6 directions, 6×6 direct transfer matrix, orthogonality of weights
- **Split**: closed-form ridge on `analysis_train_250` (22,686 records) → `analysis_val` (9,164 records)
- **Script**: `experiments/stage1_analysis/q6_directions.py`
- **Results**: `experiments/stage1_analysis/results/q6_directions.json`

| Direction | 1×1 linear spatial val (R²) | linear pointer val (R²) | 4-model common `all_np` pointer val (R²) |
|---|---:|---:|---:|
| `tiny->small` | 0.1147 (0.837) | 0.3028 (0.500) | 0.3167 (0.357) |
| `tiny->base_plus` | 0.1825 (0.759) | 0.3180 (0.457) | 0.3306 (0.336) |
| `tiny->large` | 0.2614 (0.651) | 0.4312 (0.384) | 0.4952 (0.306) |
| `small->base_plus` | 0.1661 (0.780) | 0.2968 (0.494) | 0.3205 (0.357) |
| `small->large` | 0.2433 (0.675) | 0.3746 (0.465) | 0.4630 (0.351) |
| `base_plus->large` | 0.2325 (0.689) | 0.3940 (0.437) | 0.4948 (0.306) |

*(Note: `all_np` is the intersection of records where all 4 models are `nonconditioning` and agree on `presence > 0`: `16,288 / 6,278` records.)*

- **6×6 direct transfer matrix**: applying the linear matrix fitted on one direction directly to the other 5 directions gives
  - **spatial off-diagonal error = 1.227 to 101.03** (diagonal = `0.115 to 0.261`)
  - **pointer off-diagonal error = 1.339 to 4.976** (diagonal = `0.297 to 0.431`)
  - Cosine similarity between `W_spatial` matrices of different directions is always **-0.046 to +0.062** (orthogonal).
- **Interpretation**: the coordinate bases of the four models are independently rotated, so directly sharing or transferring weights in the raw input/output space is not possible.

### F12. Composition consistency, linear CKA, and shared-latent factorization (`D_t @ E_s`)
- **Split**: `analysis_train_250` → `analysis_val`
- **Scripts**: `experiments/stage1_analysis/q6_directions.py`, `experiments/stage1_analysis/q4_q5_q6_pointer_fixed.py`
- **Results**: `q6_directions.json`, `q4_q5_q6_pointer_fixed.json`

1. **2-hop composition vs direct map (`q6_directions.py`)**:
   - `tiny->small->base_plus`: spatial `0.1886` vs `0.1825` (`+0.0062`, `W cos=0.856`), pointer `0.3349` vs `0.3180` (`+0.0169`, `cos=0.757`)
   - `tiny->small->large`: spatial `0.2710` vs `0.2614` (`+0.0096`, `cos=0.852`), pointer `0.4446` vs `0.4312` (`+0.0134`, `cos=0.782`)
   - `tiny->base_plus->large`: spatial `0.2874` vs `0.2614` (`+0.0259`, `cos=0.775`), pointer `0.4539` vs `0.4312` (`+0.0227`, `cos=0.754`)
   - `small->base_plus->large`: spatial `0.2724` vs `0.2433` (`+0.0292`, `cos=0.632`), pointer `0.4060` vs `0.3746` (`+0.0314`, `cos=0.691`)
2. **Pairwise linear CKA between models (`analysis_val`)**:
   - spatial: `tiny-small` **0.879**, `small-base_plus` **0.799**, `tiny-base_plus` **0.783**, `base_plus-large` **0.728**, `small-large` **0.705**, `tiny-large` **0.688**.
   - `all_np` pointer: `0.249` (`tiny-large`) to `0.340` (`tiny-small`).
3. **Shared-latent linear factorization (`D_t @ E_s`, 3 encoders + 3 decoders) vs 6 independent matrices (`W_{s->t}`)**:
   - **Spatial, mean over 6 directions**: 6 independent ridges = **`0.2001`**; shared latent `d=32`: `0.2156 (+0.0155)`, `d=48`: `0.2079 (+0.0078)`, `d=64`: **`0.2069 (+0.0068)`**.
   - **Pointer (`all_np`), mean over 6 directions**: 6 independent ridges = **`0.4035`**; shared latent `d=16`: `0.4167 (+0.0132)`, `d=32`: `0.4163 (+0.0128)`, `d=64`: **`0.4148 (+0.0114)`**.
   - **Interpretation**: geometric representational similarity is high (spatial CKA 0.69–0.88), but tying the per-model linear encoders/decoders to one shared latent space incurs a consistent loss in every one of the 6 directions (`spatial +0.0068`, `pointer +0.0114`), due to asymmetric pairwise projections.

---

## Question 7. Effect of data amount

### F13. Data-scale experiment with fixed steps (`2,500 steps`) and closed-form linear models (`N = 50, 200, 800, 3443`)
- **Split**: `analysis_train_{50, 200, 800, all}` (strictly nested) → fixed `analysis_val` (100 videos, 9,164 records), direction `tiny->large`
- **Train evaluation subset**: true train loss measured in `eval()` mode after training, on `analysis_train_50` (50 videos), which is contained in every N
- **Split baseline offset (`target_mean`)**: `analysis_train_50` = `1.5252` (sp `0.7607`, pt `0.7646`) vs `analysis_val` = `1.4474` (sp `0.7477`, pt `0.6997`) → **`analysis_val` is easier by `-0.0778` at baseline (sp `-0.0130`, pt `-0.0648`)**
- **Script**: `experiments/stage1_analysis/q7_scaling_clean.py`
- **Results**: `experiments/stage1_analysis/results/q7_scaling_clean.json`

| Model family | N (videos) | `tr_ev` (50 videos) sp / pt / tot | `val` sp (± vid SE) | `val` pt (± vid SE) | `val` state_loss (± vid SE) |
|---|---:|---:|---:|---:|---:|
| Closed-form linear (`exact_1x1` sp + `B1_pt_meta` pt) | 50 | — / 0.4330 / — | 0.2631 (±0.0029) | 0.4125 ± 0.0396 | 0.6756 |
| Closed-form linear (`exact_1x1` sp + `B1_pt_meta` pt) | 200 | — / 0.3549 / — | 0.2618 (±0.0031) | 0.3877 ± 0.0394 | 0.6495 |
| Closed-form linear (`exact_1x1` sp + `B1_pt_meta` pt) | 800 | — / 0.3852 / — | 0.2612 (±0.0031) | 0.3777 ± 0.0385 | 0.6389 |
| Closed-form linear (`exact_1x1` sp + `B1_pt_meta` pt) | 3,443 | — / 0.3832 / — | 0.2610 (±0.0031) | **0.3744 ± 0.0383** | 0.6354 |
| `ModerateNonlinearJoint` (fixed 2,500 steps) | 50 | 0.1528 / 0.2114 / 0.3641 | 0.1886 ± 0.0039 | 0.5376 ± 0.0521 | 0.7262 ± 0.0547 |
| `ModerateNonlinearJoint` (fixed 2,500 steps) | 200 | 0.1733 / 0.4114 / 0.5847 | 0.1782 ± 0.0045 | 0.3957 ± 0.0400 | 0.5739 ± 0.0436 |
| `ModerateNonlinearJoint` (fixed 2,500 steps) | 800 | 0.1774 / 0.4347 / 0.6121 | 0.1748 ± 0.0040 | 0.3840 ± 0.0390 | 0.5589 ± 0.0420 |
| `ModerateNonlinearJoint` (fixed 2,500 steps) | 3,443 | 0.1785 / 0.4425 / 0.6210 | 0.1737 ± 0.0040 | 0.3854 ± 0.0390 | 0.5591 ± 0.0420 |
| `S8UNetGlobal+meta` (spatial only, 2,500 steps) | 200 | 0.1501 / — / — | 0.1797 ± 0.0050 | — | — |
| `S8UNetGlobal+meta` (spatial only, 2,500 steps) | 800 | 0.1659 / — / — | 0.1707 ± 0.0045 | — | — |
| `S8UNetGlobal+meta` (spatial only, 2,500 steps) | 3,443 | 0.1720 / — / — | **0.1683 ± 0.0045** | — | — |

Paired bootstrap comparisons (step count controlled, 2,500 steps):
- **`UNet+meta` vs `S6+meta` (`ModerateNonlinearJoint` sp): reversal with scale**:
  - `N=200`: `+0.00149 ± 0.00073` (CI95 `[+0.00011, +0.00297]`, `p_better=0.016`) — at `N=200` UNet is worse due to overfitting.
  - `N=800`: **`-0.00414 ± 0.00070`** (CI95 `[-0.00546, -0.00273]`, `p_better=1.000`) — reversed.
  - `N=3,443`: **`-0.00539 ± 0.00062`** (CI95 `[-0.00661, -0.00416]`, `p_better=1.000`) — gap widens (the earlier `q7_scaling.py` 2-epoch, 5,226-step `S6` reached `0.1653`, improving further with more gradient steps).
- **`N=3,443` pointer: nonlinear MLP vs closed-form regime linear (`B1_pt_meta`)**:
  - `ModerateNonlinearJoint` pointer (`0.3854`) − closed-form `B1_pt_meta` (`0.3744`) = **`+0.0110 ± 0.0031`** (CI95 `[+0.0051, +0.0170]`, `p_better=0.000`).
  - That is, **even with the full data (`N=3,443`), the single-record nonlinear MLP still trails the closed-form regime linear `B1_pt_meta` by `+0.0110`.** (In the earlier `q7_scaling.py`, the nonlinear model only appeared to win because the SGD linear model it was compared to (`0.3919`) was under-converged.)
- **Summary**:
  1. Closed-form `1×1` spatial linear saturates already at `N=200` (`0.2618 -> 0.2610`), while the closed-form regime-linear pointer keeps improving up to `N=3,443` (`0.4125 -> 0.3877 -> 0.3777 -> 0.3744`).
  2. Nonlinear / multi-scale spatial models (`S6`, `UNet`) were data-limited (overfitting) at `N=50–200`, but overfitting goes away at `N=800–3443`, where the high-capacity multi-scale `UNet+meta` significantly beats `S6+meta` (`-0.00539`).
  3. Accounting for the baseline difficulty offset (`val - train50 = -0.0778`), for `ModerateNonlinearJoint` at `N=3,443`: `tr_ev(0.6210) - 0.0778 = 0.5432` vs `val(0.5591)`, so a residual generalization gap of about `+0.016` (mostly pointer) remains.

---

## Additional baseline diagnostics (for the J&F hypotheses in `docs/04_evaluation.md`)

### F14. Foreground vs background spatial error, output norm shrinkage, cosine similarity, and 4-token pointer breakdown
- **Split**: `analysis_train_250` → `analysis_val`
- **Scripts**: `experiments/stage1_analysis/q3_spatial_controlled.py` (`C1_S6_plus_meta`), `q4_q5_q6_pointer_fixed.py` (`B4_B1_plus_resid_pt_cross`, `~ic & s_pres & t_pres`)
- **Results**: `q3_spatial_controlled.json`, `q4_q5_q6_pointer_fixed.json`

| Direction | Spatial foreground (top 20%) / background (bottom 80%) MSE | Spatial fg/bg ratio | Spatial norm ratio / pixel cosine | Pointer 4-token MSE `[t0, t1, t2, t3]` | Pointer norm ratio / cosine |
|---|---:|---:|---:|---:|---:|
| `tiny->large` | 0.2296 / 0.1722 | **1.333×** | 0.9066 / 0.9024 | `[0.565, 0.407, 0.544, 0.440]` | **0.8076** / 0.7964 |
| `base_plus->large` | 0.1941 / 0.1541 | **1.260×** | 0.9159 / 0.9141 | `[0.571, 0.405, 0.553, 0.437]` | **0.8078** / 0.7984 |
| `small->large` | 0.2056 / 0.1599 | **1.286×** | 0.9150 / 0.9103 | `[0.528, 0.384, 0.511, 0.412]` | **0.8181** / 0.8095 |
| `tiny->small` | 0.1193 / 0.0908 | **1.313×** | 0.9509 / 0.9498 | `[0.388, 0.319, 0.270, 0.315]` | **0.8508** / 0.8778 |

- **Summary**:
  1. Translators trained with MSE regress toward the mean, so their output L2 norm is smaller than the target's (spatial `0.907–0.951`, pointer `0.808–0.851`).
  2. Spatial error is **26%–33%** higher on the foreground (top 20% of pixels by spatial deviation energy) than on the background.
  3. In SAM2.1 the pointer vector is split into four 64-dim cross-attention tokens (`256 = 4 × 64`). Its error is not uniform across tokens: for the `large` target, **tokens 0 and 2 (`0.51–0.57`) have about 30–38% more error than tokens 1 and 3 (`0.38–0.44`)**.
