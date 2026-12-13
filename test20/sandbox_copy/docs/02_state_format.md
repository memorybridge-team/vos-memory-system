# 2. State 형식과 SAM2.1이 메모리를 읽는 방식

## 파일

`data/states/<model>/<key>.pt` 하나가 한 모델의 한 case입니다. `torch.load(..., weights_only=True)`로 읽습니다.

| key | dtype | shape | 내용 |
|---|---|---|---|
| `spatial` | bfloat16 | `[K, 64, 64, 64]` | 기록별 spatial memory (채널, 높이, 너비). 입력 영상 1024×1024의 stride 16 |
| `pointer` | float32 | `[K, 256]` | 기록별 object pointer |
| `presence_logit` | float32 | `[K]` | 객체 존재 점수(0보다 크면 있음) |

`K`는 case의 기록 수입니다(5~16, 대부분 16). 기록 순서와 프레임 정보는 `data/manifest.jsonl`에 있고 네 모델이 같습니다.

## manifest.jsonl (한 줄 = 한 case)

| 필드 | 뜻 |
|---|---|
| `key` | 파일 이름. `<dataset>_<video>_obj<id>_switch<원본 프레임 번호>` |
| `dataset`, `video_id`, `object_id` | 출처 |
| `split` | `train` 또는 `dev` (비디오 단위로 나눔) |
| `switch_frame` | 런타임 프레임 번호로 본 switch frame `t`. 긴 비디오는 프레임을 건너뛰어 읽었으므로 key의 원본 번호와 다를 수 있음 |
| `frame_count` | 그 비디오에서 추적한 프레임 수 |
| `records` | `K` |
| `frame_index[k]` | 기록 `k`가 만들어진 런타임 프레임 번호 |
| `is_conditioning[k]` | prompt가 주어진 프레임의 기록인지 |
| `valid[k]` | 실제 기록인지 (padding이면 False) |
| `spatial_used[k]` | target이 프레임 `t+1`을 처리할 때 이 기록의 spatial memory를 읽는지 |
| `pointer_used[k]` | target이 프레임 `t+1`을 처리할 때 이 기록의 pointer를 읽는지 |
| `sha256` | 모델별 파일 checksum |

`frame_offset = switch_frame - frame_index`는 로더가 계산해 줍니다(0이 switch frame 자신).

## SAM2.1이 메모리를 읽는 방식

코드는 `third_party/sam2/sam2/modeling/sam2_base.py`의 `_prepare_memory_conditioned_features`에 있습니다. 설정은 `third_party/sam2/sam2/configs/sam2.1/`에 있습니다. 요점은 다음과 같습니다.

- **spatial memory**: 현재 프레임을 처리할 때 conditioning 기록 전부와 직전 `num_maskmem - 1 = 6`개 non-conditioning 기록을 읽습니다. 각 기록에 target의 spatial positional encoding과 시간 위치 임베딩 `maskmem_tpos_enc`를 더한 뒤 memory attention의 key/value로 씁니다.
- **object pointer**: conditioning 기록과 직전 최대 15개 기록의 pointer를 읽습니다(`max_obj_ptrs_in_encoder = 16`). 256차원 pointer는 `mem_dim = 64` 단위 토큰 4개로 쪼개져 key/value에 붙고, 시간 거리 임베딩(`obj_ptr_tpos_proj`)이 더해집니다.
- 따라서 프레임 `t+1`에서는 `spatial_used`인 기록의 spatial memory와 `pointer_used`인 기록의 pointer만 읽습니다. 프레임이 진행되면 target이 직접 만든 새 기록이 창(window)을 채우면서 번역된 non-conditioning 기록은 차례로 빠집니다. **conditioning 기록은 비디오가 끝날 때까지 계속 읽힙니다.**
- 객체가 없다고 판단된 프레임의 기록에는 SAM2.1이 학습된 "no object" 임베딩이 섞여 있습니다(`no_obj_embed_spatial`, `no_obj_ptr`).
- memory attention은 이 key/value를 현재 프레임의 이미지 특징(target의 이미지 인코더 출력)과 cross-attention 합니다. 번역된 메모리는 결국 target의 이미지 특징과 짝이 맞아야 쓸모가 있습니다.

## 손실 정의에서 쓰는 단위

- spatial 오차는 기록별로 `64×64×64` 원소 평균, pointer 오차는 기록별로 256 원소 평균입니다.
- 각 항은 target 모델의 train RMS(`data/stats.json`의 `normalization_scales`)의 제곱으로 나눕니다.
