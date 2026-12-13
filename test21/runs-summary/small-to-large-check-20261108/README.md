# Small→Base+ translator를 Small→Large에 쓸 수 있는가 (2026-11-08)

실행: gpu-server `/workspace/cmmt-design-review-20261104` (design review 평가기). 이 폴더는 그 결과와 코드의 사본이다.

## 결론

쓸 수 없다. Base+용 translator 3개 모두 21 case 전부에서 J&F 0이다.

- 원인은 SAM2 모델 크기마다 메모리 좌표계가 다르다는 데 있다. Translator는 Base+ 좌표계를 배웠다.
- 다만 Large 상태에 직접 맞춘 선형 변환이 spatial 상태의 대부분을 복구한다(R² .69).
- 이 결과가 [closed-form-slb-20261108](../closed-form-slb-20261108/REPORT.md)(Large용 선형 변환)과 [feat-path-20261109](../feat-path-20261109/README.md)(feature 경로)로 이어졌다.

## Live J&F: PUMaVOS, 전환 50%, 21 case

| 방법 | J&F |
|---|---:|
| OLV | 76.85 |
| Large 단독 (`base`) | 76.60 |
| Large 자신의 상태를 주입 (`target_ref`) | 76.60 |
| Small 단독 | 74.96 |
| Small 상태를 변환 없이 (`direct`) | 0.21 |
| 논문 Translator r2 (`paper`) | 0.00 |
| e2e3_ctx | 0.00 |
| e2e3_ctx + pin5 | 0.00 |

- Translator 3개는 21 case 모두에서 정확히 0이다(최댓값도 0).
- `target_ref`는 모든 case에서 Large와 같다. 평가기와 상태 주입 경로는 정상이다.
- PUMaVOS 26개 영상 중 21개에서 멈췄다. 결과가 분명해서 사용자가 중단했다.
- 실행: `code/run_large.sh`(GPU별 shard 2개)와 `code/unseen_large.py`. 후자는 design review 평가기(`unseen_eval` + `unseen_more`)에 Large target을 붙인 것이다. 로그는 `logs/large/`에 있다.

## 원인: 모델마다 좌표계가 다르다

상태 40개(catalog에서 Large 상태가 있는 PUMaVOS·M3-VOS 앞 40개)로 쟀다. 코드는 `code/state_geometry.py`, 출력은 `state_geometry_output.txt`다.

| | spatial memory | object pointer |
|---|---:|---:|
| cosine Small–Base+ | −0.008 | 0.014 |
| cosine Small–Large | −0.053 | −0.070 |
| cosine Base+–Large | 0.041 | −0.011 |
| 논문 Translator 출력 vs Base+ | 0.922 | 0.859 |
| 논문 Translator 출력 vs Large | 0.050 | −0.009 |
| RMS Small / Base+ / Large | 1.000 / 0.796 / 1.416 | 0.762 / 0.635 / 0.605 |

- 세 모델의 메모리는 모양이 같지만 서로 cosine이 거의 0이다.
- Translator 출력은 Base+와 .92로 맞고 Large와는 .05다.
- Large의 spatial memory는 크기(RMS)도 Base+의 약 1.8배다.

## 선형 ridge R²

코드는 `code/linear_r2.py`, 결과는 `linear_r2.json`이다. Fit 800 case, test 478 case(M3-VOS 400 + PUMaVOS 78), λ = 1e-3.

| 쌍 | spatial 1×1 | spatial 3×3 | pointer | 변환 없이 spatial / pointer |
|---|---:|---:|---:|---:|
| Small→Base+ | .751 | .781 | .209 | −2.35 / −4.61 |
| Small→Large | .635 | .689 | .198 | −1.00 / −4.17 |
| Base+→Large | .656 | .718 | .213 | −0.69 / −3.19 |
| Large→Base+ | .738 | .777 | .198 | −4.34 / −3.85 |

- 모델 간 차이의 대부분은 선형 기저 변환으로 설명된다. Large 쪽이 spatial R²로 약 .09 어렵다.
- Pointer는 모든 쌍에서 약 .20이다. Large라서 더 어렵지는 않다.
- R²는 J&F가 아니다. Small→Base+는 R² .78이었지만 end-to-end 파인튜닝이 필요했다.

## 파일

| 경로 | 내용 |
|---|---|
| `live_cases/` | 21 case 원값(unseen_eval case schema) |
| `logs/large/pumavos_{0,1}.log` | shard별 실행 로그 |
| `linear_r2.json` | ridge R² |
| `state_geometry_output.txt` | cosine·RMS 출력 |
| `code/` | `unseen_large.py`, `run_large.sh`, `linear_r2.py`, `state_geometry.py` |

서버 원본은 `/workspace/cmmt-design-review-20261104`의 `code/`, `runs/unseen/large_pumavos/`, `runs/analysis/linear_r2.json`, `logs/large/`다. `code/`의 스크립트는 그 폴더의 평가기와 `env28.sh` 환경이 있어야 돈다.
