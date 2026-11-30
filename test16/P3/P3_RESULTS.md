# P3 · Cutie-small → Cutie-base temporal state transfer

**Direct copy is executable, but it failed on one of the two videos.** Both models passed exact same-model restoration. On the two-object sequence, copying the complete Small state into Base produced zero post-switch J&F at both cuts. Supplying the paired Base-native pixel-memory addresses and values recovered nearly all of Base's quality. This isolates a priority for replay-free transfer research. The experiment does not establish that a learned Translator is necessary or that object count explains the difference.

## Protocol and controls

Official v1.0 MEGA weights, source revision ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a, deterministic FP32 on RTX 4080 SUPER, AMP/TF32/flip disabled. Zero-based cuts immediately after frames 4 and 5 bracket the first periodic write. On each full DAVIS 480p sequence, t+1 starts the evaluated suffix. Small and Base receive the same frame-zero ground-truth prompt. No suffix annotation or Base reference state is used by the direct-copy path. No training, parameter search or model selection was performed. [Exact same-model controls](SAME_MODEL_RESULTS.md) · [Asset hashes](approved-assets.sha256)

- **Small only / Base only** continue in their own feature spaces. **Full replay** reprocesses all 5 or 6 prefix RGB frames on Base, then continues. Every replayed output label map equals Base-only on the suffix; first post-cut readout MSE is zero in all four cases.
- **Mask restart** processes frame zero and the cut RGB on Base using the original mask and Small’s hard cut prediction. Every annotated object was predicted visible on that cut frame. This baseline requires access to two historical RGB frames. Its next write is scheduled from the mask anchor.
- **Direct copy** serializes the complete supported state and restores it into a new core that owns the Base network. No historical RGB is read on switch. The object registry, previous soft mask and update clocks accompany the feature state.
- **Metric.** Compute DAVIS region J and boundary F for every first-frame ID on every suffix frame, masking void pixels. Average J and F equally, then average objects equally, then frames equally within each video/cut. Tables use percentage points. This includes absent objects under the DAVIS metric conventions; the score is not restricted to frames with visible ground truth. The suffix lengths are 45, 44, 75 and 74. Two cuts on one video overlap and are not independent samples.

## Segmentation results

Mean post-switch J&F through the end of the sequence.

| Method | blackswan, t=4 | blackswan, t=5 | bmx-trees, t=4 | bmx-trees, t=5 |
| --- | --- | --- | --- | --- |
| Small only | 97.72 | 97.70 | 77.98 | 77.87 |
| Base only | 97.67 | 97.65 | 79.50 | 79.39 |
| Base full replay | 97.67 | 97.65 | 79.50 | 79.39 |
| Two-anchor mask restart | 97.71 | 97.64 | 79.49 | 79.18 |
| Small → Base direct copy | 96.16 | 96.03 | 0.00 | 0.00 |

First frame after the switch.

| Method | blackswan, t=4 | blackswan, t=5 | bmx-trees, t=4 | bmx-trees, t=5 |
| --- | --- | --- | --- | --- |
| Small only | 98.29 | 98.26 | 85.88 | 87.37 |
| Base only | 98.49 | 98.40 | 87.38 | 88.99 |
| Base full replay | 98.49 | 98.40 | 87.38 | 88.99 |
| Two-anchor mask restart | 98.25 | 98.38 | 88.55 | 87.35 |
| Small → Base direct copy | 88.80 | 86.41 | 0.00 | 0.00 |

![Per-frame post-switch J&F for both sequences and both cuts](post_switch_quality.png)

On blackswan the first-frame penalty shrinks over the suffix. On bmx-trees every per-object J and F score of direct copy is zero throughout both suffixes. A direct-copy rerun counted foreground pixels. At cut 4, the next prediction assigned 680 and 52 pixels to IDs 1 and 2, with zero J and F for both. Every later prediction was all background. At cut 5, every subsequent prediction was all background from the first step. Both IDs were present in Small’s prediction at both cuts. [Per-frame foreground counts](bmx_foreground_check.json) Mask restart is within approximately 0.21 J&F points of Base in every case. Its extra frame access matters when comparing it with a replay-free interface.

## Memory-group interventions

Mean post-switch J&F. Each replacement starts from the identical direct-copy snapshot and substitutes only the stated group from a separately computed Base prefix. These substitutions are **offline oracles**. The resets need only the source state. Each reset occurs once at the cut, and future state updates proceed normally. Stored values for all objects in a bucket are replaced together; object-summary sums and masses stay paired.

| Method | blackswan, t=4 | blackswan, t=5 | bmx-trees, t=4 | bmx-trees, t=5 |
| --- | --- | --- | --- | --- |
| Small → Base direct copy | 96.16 | 96.03 | 0.00 | 0.00 |
| Replace address + values | 97.39 | 97.39 | 79.29 | 79.28 |
| Replace address only | 96.47 | 96.60 | 41.69 | 41.30 |
| Replace values only | 0.00 | 0.03 | 40.29 | 37.60 |
| Replace sensory | 96.83 | 96.21 | 76.68 | 71.66 |
| Replace sum + mass | 96.56 | 96.31 | 0.04 | 33.65 |
| Replace previous probabilities | 96.11 | 96.03 | 0.00 | 0.00 |
| Zero values | 96.75 | 96.38 | 53.32 | 7.49 |
| Zero sensory | 96.66 | 96.22 | 0.00 | 27.42 |
| Zero sum + mass | 95.77 | 95.82 | 0.00 | 0.46 |
| Zero previous probabilities | 95.68 | 95.89 | 0.00 | 0.62 |

The joint memory substitution recovered 79.29/79.28 on bmx-trees, within 0.22 points of Base. Either component alone gave 37.60–41.69. Value-only replacement on blackswan was especially damaging, despite the values coming from Base. Sensory replacement also helped bmx-trees (71.66–76.68), and summary replacement was cut-sensitive. Removing the copied values rescued part of the loss in one bmx-trees cut but much less in the other. These interactions make single-group score changes conditional on the rest of the copied state; they are not additive importance estimates.

## Retrieval and representation evidence

On the first subsequent RGB, use the same Base query and query selection twice, changing only the stored key and shrinkage from Small to Base. Compare top-30 token sets per query position, then average their shared fraction over the padded stride-16 grid (1,620 locations). Before eviction, token indices in this experiment address the same written frame and position. Overlap can be low even when the final mask remains usable.

| Video | Cut | Stored tokens | Top-30 retained | Readout MSE | NMSE | Cosine | R² |
| --- | --- | --- | --- | --- | --- | --- | --- |
| blackswan | 4 | 1620 | 2.53% | 2.203 | 0.653 | 0.643 | 0.030 |
| blackswan | 5 | 3240 | 1.48% | 2.118 | 0.737 | 0.628 | -0.083 |
| bmx-trees | 4 | 1620 | 3.63% | 3.251 | 0.824 | 0.570 | -0.146 |
| bmx-trees | 5 | 3240 | 2.29% | 2.978 | 0.849 | 0.601 | -0.176 |

Readout here is the final object-transformer pixel output, before decoding. NMSE divides MSE by the reference mean-square, and R² uses reference variance. Across the four cuts, stored key cosine was −0.116 to −0.002, while previous-mask cosine was 0.974 to 0.999. Each case JSON records MSE, NMSE, cosine, R², mean and standard deviation for keys, shrinkage, per-object values, sensory maps, sum/mass, and last mask. Learned slot indices denote configured positions; semantic alignment has not been established. At t=5 the newly written values can also reflect different previous predictions. These statistics alone cannot diagnose causality. [Baseline and representation data](fifo-cross-full/) · [Ablations and top-k overlap](fifo-cross-ablations/)

## Switching cost

| Video | Cut | Snapshot MB | Export ms | Import ms | Copy total ms | Mask restart ms | Replay ms | Import Δpeak MiB | First Base step after copy ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| blackswan | 4 | 7.08 | 5.67 | 2.70 | 8.37 | 14.12 | 52.84 | 6.78 | 13.03 |
| blackswan | 5 | 9.16 | 3.88 | 1.69 | 5.57 | 13.50 | 64.84 | 8.73 | 11.33 |
| bmx-trees | 4 | 12.07 | 4.51 | 2.06 | 6.57 | 17.72 | 67.32 | 12.25 | 18.69 |
| bmx-trees | 5 | 15.81 | 5.61 | 2.55 | 8.16 | 17.83 | 85.71 | 15.07 | 15.02 |

Timings are synchronized single observations with model weights resident and RGB already on-device. Copy total includes local host serialization and import; no inter-host network transfer or checkpoint startup is included. Replay and mask figures cover prefix reconstruction; first-step latency is separate and includes observation hooks. GPU memory is incremental peak PyTorch-allocated bytes relative to the start of that operation, not total process memory. Export added zero peak allocated GPU bytes in all four calls. Raw records include peak allocation and timing for each method’s first new step. These observations are insufficient for a production latency claim.

## Long-term same-model check

Separately enabled the native long-term store on bmx-trees and used the first populated LT bank as the handoff boundary. It appeared at t=45 with 128 prototype keys. Small→Small and Base→Base each matched at import and on all 34 subsequent frames, through frame 79. Repeated uninterrupted runs also matched. This demonstrates same-model restoration with existing LT prototypes. Cross-model scores above use standard FIFO. Multi-bucket switching, LT eviction near saturation, late object additions and post-deletion mask lineage remain outside the real-video pilot. [LT control records](lt-controls/)

## Research decision

P3 supports H1 for the tested same-model configurations. For H2/H3, direct copy can markedly degrade segmentation, and the address/value pair is the strongest consistent recovery intervention on the failing video. Exact copy suffices for the verified registry and schedule bookkeeping. The experiments do not identify a universal minimum tensor set or demonstrate that every learned component needs translation. A replay-free next-stage candidate would address the paired pixel-memory read first, compare against direct copy, and retain sensory as a separate candidate. If two historical RGB anchors are available, mask restart is the practical comparison to beat. Wider multi-object and long-video evidence is needed before choosing or training a Translator.

## Reproduction and review

The primary and extended runs used the same four cases; shared per-frame J/F measurements were checked exactly across the two runs. Launch from /workspace/cutie-p3-20261129 on gpu-server using the existing environment below. Use distinct output directories on rerun.

```bash
source /workspace/memory-resume-20261120/env.sh
export PYTHONPATH="$PWD/upstream:$PWD/code:/workspace/cmmt-large-prep-20261103/source/src/vos_memory_inspector/_vendor:$PYTHONPATH"
python3 code/cross_model_pilot.py --config upstream/cutie/config --weights weights --davis data/sam2/data/DAVIS --out NEW_PRIMARY
python3 code/cross_model_pilot.py --config upstream/cutie/config --weights weights --davis data/sam2/data/DAVIS --extended --out NEW_EXTENDED
```

[Runner](cross_model_pilot.py) · [Progress and decisions](../P3_진행기록.md) · [Independent advisor notes](../P3_supervision_log.md)
