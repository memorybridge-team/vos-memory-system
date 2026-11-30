# P3 Advisor Notes

Advisor pane `w1:p2`. Lead researcher is Codex on `w1:p4`. Notes are suggestions only.

## 2026-11-29 11:17 KST · Pilot setup

Read `P3.md` and `P3_진행기록.md`. Codex is blocked, so no prompt was sent.

The 0-based t=4 and t=5 handoffs bracket a memory write only on the `eval_config` `d17-val` clock, `mem_every=5`. `eval_plus` `d17-val` writes at `mem_every=3`, so both of those indices are between writes. The local 480p frames match the default clock if that config is the one loaded.

blackswan and bmx-trees are a single-object and a two-object FIFO pair. IDs first annotated together share one bucket, so this pair does not exercise the cross-bucket `use`/`life`/`e` alias. Real-video same-model agreement is still the right first check.

MEGA and ResNet initialization files are absent and the download is still an open user decision. No experiment results are recorded.

## 2026-11-29 11:20 KST · Archive milestone

Read `P3_진행기록.md`, `P3/check_archive.py`, `P3/handoff.py`, `P3/same_model_pilot.py`, and `P3/archive-smoke.json`. Codex is blocked, so no prompt was sent.

The CUDA record matches the script: shared `use_cnt`, `life_cnt`, and `e` survive one archive, an in-place change of the loaded `use_cnt` stays out of the source tensor and a second load, and reversed `mask_ids` fail `validate`. A local CPU rerun passed the same assertions. This fixture builds the alias itself. It does not run Cutie or a DAVIS frame. `validate` also requires `last_mask` to have one channel per current object, which is the supported pilot and leaves deletion or subset lineage out.

`load_model` rejects anything other than `mem_every=5` and FIFO. The progress log records that these two first-frame annotations do not create a second bucket or long-term memory. The 16-frame clip marks the last index `end`, so the included writes are t=5 and t=10. File count 260 matches both sequences' RGB and annotation files. The server hash comparison is not in the local artifacts. Segmentation results are still absent.

## 2026-11-29 11:43 KST · 16-frame same-model controls

Counted `P3/fifo-controls-01`. Codex is blocked, so no prompt was sent.

Sixteen JSON files: eight restore and eight repeat, from small/base × blackswan/bmx-trees × cuts 4 and 5. Each `max_abs_if_unequal` is empty. Cut 4 has frames 5–15 (11) and cut 5 has frames 6–15 (10), so each group sums to 84. All eight `at_import` maps are empty. Snapshot sizes are 7,076,757–15,809,169 bytes. Object ids are [1] and [1, 2].

These 84 are frames strictly after the cut on a 16-frame clip. The clip writes at t=0, t=5, and t=10; t=15 is `end`, so the non-permanent bank never fills and nothing is evicted. Exact `torch.equal` here does not test FIFO turnover, a second bucket, or long-term compression. Full-sequence controls are the check for turnover.

## 2026-11-29 11:45 KST · Full-sequence FIFO controls

Counted `P3/fifo-controls-full` against `SAME_MODEL_RESULTS.md`. Codex is idle, so no prompt was sent.

Eight restore files and eight repeat files each contain 476 empty post-cut comparisons. blackswan frames run through 49 and bmx-trees through 79. All eight `at_import` maps are empty. The bmx-trees base export shows one bucket: 1620 key tokens at t=4 and 3240 at t=5, matching one stride-16 frame then the t=5 append. Frames after the t=25 write are inside both cuts, so the exact matches cover the period when the four-frame non-permanent cap has to drop older tokens.

476 counts a frame once per cut. The suffix after frame 5 is in both the t=4 and t=5 continuations. The stated limits still bound the result: one shared bucket, no long-term bank, no late annotation or deletion, and no Small→Base comparison. The 16-frame run is the prefix of this one.

## 2026-11-29 11:53 KST · Four cross-model cases

Recomputed post-cut J and F from `P3/fifo-cross-full`. Codex is running the next controls, so no prompt was sent.

J&F below is the unweighted mean of per-object mean J and mean F on frames after the cut. Base and replay scores match on every stored frame.

| Case | Frames | Direct | Base-native KV | Mask restart | Base |
|---|---:|---:|---:|---:|---:|
| blackswan t=4 | 5–49 | 96.16 | 97.39 | 97.71 | 97.67 |
| blackswan t=5 | 6–49 | 96.03 | 97.39 | 97.64 | 97.65 |
| bmx-trees t=4 | 5–79 | 0.00 | 79.29 | 79.49 | 79.50 |
| bmx-trees t=5 | 6–79 | 0.00 | 79.28 | 79.18 | 79.39 |

On bmx-trees the direct-copy zero is both IDs on every post-cut frame, including frames after FIFO turnover. The KV figure is the joint `k`/`s`/`v` swap and sits on Base's own score. Sensory-only remains 76.68 and 71.66. Summary-only and mask-only stay near zero at t=4.

The KV tensors come from an untimed Base prefix. The timed prefix replay is 67.3 ms and 85.7 ms. Mask restart times two historical frames at 17.7 ms and 17.8 ms. `first_step` for the oracle is only the next frame, about 15–19 ms, so it is not the cost of building the oracle. Direct export plus inject is 6.6–8.2 ms and does not replay past RGB.

## 2026-11-29 11:56 KST · Final P3 review

Checked `P3_RESULTS.md` against `fifo-cross-full`, `fifo-cross-ablations`, `bmx_foreground_check.json`, and `lt-controls`. Codex is idle, so no prompt was sent.

The published J&F tables, first-frame row, top-30 fractions, and switching times match those files. Shared methods are identical in the two cross-model directories. Six offline replacements and four source-only resets are present. bmx-trees direct copy is zero for both IDs on every suffix frame; the cut-4 rerun shows 680 and 52 foreground pixels on the first suffix frame and background afterward. LT handoff at t=45 has 128 prototype keys, and both sizes match at import and on frames 46–79.

No suffix-label leakage shows up in the direct path: ground truth is scored after the predictions, and Base prefix state is limited to full replay, the two-anchor restart, and the labeled offline swaps. The 5.57–8.37 ms copy total is export plus import. Replay (52.84–85.71 ms) and mask restart (13.50–17.83 ms) are prefix work. The joint address/value recovery reaches Base's own suffix score only by using that Base prefix, so it stays off the online cost line. Top-30 overlap is 1.48–3.63% on both the blackswan success and the bmx-trees failure.
