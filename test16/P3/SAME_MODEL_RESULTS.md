# Same-model continuation on DAVIS 2017

Cutie-small and Cutie-base each resumed exactly from an exported FIFO state in this two-video pilot. An independent model instance with the same MEGA weights processed the next RGB after the snapshot. The target saw no historical RGB or annotations after import.

| Scope | Restored cases | Exact post-cut comparisons | Exact repeated uninterrupted controls |
|---|---:|---:|---:|
| First 16 frames per video | 8 | 84/84 | 84/84 |
| Full sequences, including FIFO turnover | 8 | 476/476 | 476/476 |

The two scopes overlap. A comparison is one frame at one model size, video, and cut. Exact means PyTorch tensor values matched elementwise, dtype/device and shape matched, and the ordered metadata compared by the runner matched. At each cut the complete exported state also matched immediately after import. The per-frame probes covered the decoder's object logits, final object-transformer pixel readout, output probabilities, external-ID mask, and supported persistent state. The pilot did not instrument the attention affinity itself.

The dataset comprised blackswan (one ID, 50 frames) and bmx-trees (two IDs, 80 frames). Cuts were after zero-based frames 4 and 5, on either side of the default five-frame write. For example, on bmx-trees at t=5, a working key was FP32 [1,64,3240] and last_mask was FP32 [1,2,480,864], including horizontal padding. The earlier single-frame bank at t=4 contained 1620 tokens. Snapshots were 7.08–15.81 MB (decimal) across the four video/cut combinations.

Execution used PyTorch 2.8.0+cu128, RTX 4080 SUPER, deterministic FP32, seed 0, no TF32, no flip augmentation, and no long-term bank. The Cutie revision was ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a. Both checkpoint archives passed CRC and matched P1's tensor-metadata fingerprints. The original model sources were unmodified. The full-sequence JSON files contain the observed inventories at export, synchronized snapshot/export and injection timings, and per-frame difference records (empty when exact).

These results support same-model forward continuation on the tested configuration. Both objects in bmx-trees share one bucket. Real-video multi-bucket aliasing, late annotations/deletions, long-term consolidation and Small→Base feature alignment are separate questions. The observed repeat deviation was zero, so the proposed pilot acceptance threshold is zero for every compared tensor and exact equality for all discrete fields. The user approved this exact-equality criterion for the deterministic FP32 pilot.

[Raw full-sequence results](fifo-controls-full/) · [Short-clip results](fifo-controls-01/) · [Asset checksums](approved-assets.sha256) · [Experiment runner](same_model_pilot.py)
