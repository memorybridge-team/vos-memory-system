# Small·Base+·Large closed-form 실행 방법

공유 state catalog(`/workspace/states`, gpu-server)의 Small·Base+·Large 상태로 closed-form affine 변환을 적합하고, 실제 SAM2 주입 J&F를 평가하는 절차다. 결과와 해석은 `runs/closed-form-slb-20261108/REPORT.md`에 있다.

## 코드

| 파일 | 역할 |
|---|---|
| `large_closed_form.py` | `accumulate`: 모든 case의 FP64 충분통계를 GPU에서 누적한다. `solve`: alpha 선택·계수·상태 복원 지표와 mapper export |
| `test_large_closed_form.py` | 충분통계가 명시적 설계 행렬과 `linear_spatial.spatial_moments`에 일치하는지, export한 convolution이 행렬 계산과 같은지 검사 |
| `large_vos_eval.py` | design review의 live evaluator(`unseen_eval`+`unseen_more`)에 `lin:` source와 Large target을 추가 |
| `run_vos_jobs.sh` | 한 shard에서 Large PUMaVOS → Large M3-VOS → Base+ PUMaVOS → Base+ M3-VOS 순서로 실행 |
| `summarize_linear_vos.py` | case를 영상 단위로 묶은 paired bootstrap 요약, 이전 design review 결과와 같은 case로 결합 |
| `report_slb_tables.py` | `results.json`에서 상태 복원 표 작성 |

## 고정 규약

- Split: catalog의 `paired_split`이 fit인 22,644 case(LVOSv2·MOSEv2 train)로 적합한다. `development`인 714 case(LVOSv2 validation)로 alpha를 선택한다. MOSEv2 validation, M3-VOS, PUMaVOS, VOST는 지표만 계산한다.
- Record: 유효 record 전체, 64×64 위치 전체, padding 제외. 세 모델의 `frame_indices`·`validity`·`is_conditioning`·switch가 같아야 하며 파일 sha256을 sidecar와 대조한다.
- 회귀: FP64 raw sum → 중심화 → `linear_transfer.regression.solve`(lambda = alpha·trace(G)/d, alpha 0은 최소노름 OLS). Alpha 후보 0, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 1. Development MSE 최소, 상대 동률 1e-8이면 작은 alpha.
- Grouping: `shared`는 모든 record에 하나의 map, `split`은 conditioning record와 recent record에 각각 map을 적합한다. Alpha도 group별로 선택한다.
- 3×3은 0 padding이며 열 순서는 (dy, dx, channel)이다. 평균 입력은 record별 64×64 평균이다.

## 명령

gpu-server 작업 폴더 `/workspace/linear-transfer-large-20261108`에서 실행한다.

```bash
. /workspace/cmmt-design-review-20261104/env.sh
export PYTHONPATH=src:experiments:$PYTHONPATH CUDA_VISIBLE_DEVICES=0
python -m unittest discover -s experiments -p 'test_large_closed_form.py'
python experiments/large_closed_form.py accumulate --run runs/closed-form-slb-20261108 --workers 6
python experiments/large_closed_form.py solve --run runs/closed-form-slb-20261108
```

J&F는 torch 2.8 환경(`env28.sh`)에서 실행한다. 아래 변수는 development에서 고른 공간·포인터 map이다.

```bash
export SPATIAL_L=conv3_mean POINTER_L=pointer_mean SPATIAL_B=conv3_mean POINTER_B=pointer_mean
setsid nohup ./experiments/run_vos_jobs.sh 1 0 4 > logs/vos/slot_0.out 2>&1 &   # GPU 1에는 하나만
for s in 1 2 3; do setsid nohup ./experiments/run_vos_jobs.sh 0 $s 4 > logs/vos/slot_$s.out 2>&1 & done
```

중단 후 같은 명령을 다시 실행하면 완료된 case 파일은 건너뛴다. 충분통계 누적은 500 case마다 checkpoint를 저장하고 같은 run 폴더에서 재개한다.
