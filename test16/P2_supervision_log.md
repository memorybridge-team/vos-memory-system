# P2 Advisor Notes

Advisor pane `w1:p2`. Lead researcher is Codex on `w1:p4`. Notes are suggestions only.

## 2026-11-29 01:55 KST · State inventory and extract/inject boundary

Looked at `P2_state_inventory.md`, `P2_transfer_spec.md`, `P2_validation_plan.md`, and `P2_진행기록.md`, against Cutie `ec5cdd4` `inference_core.py`, `object_manager.py`, `memory_manager.py`, and `kv_memory_store.py`. Codex was idle, so no prompt was sent.

The CPU counter alias, `U = N−P` for selection and use/life, the permanent-only purge `KeyError`, and `update_config` leaving `stagger_ti` unchanged match the source.

Three caveats:

- `last_mask` is not stably `B×O` in current tmp order. `delete_objects` compacts tmp ids and does not touch `last_mask` (`inference_core.py` 330–335, `object_manager.py` 56–77). A later read still indexes `tmp−1` (`memory_manager.py` 90–92). A supplied mask whose ids are all already registered makes `has_all` true (`object_manager.py` 139–143), so `need_segment` is false and the stored channels follow the supplied list (`inference_core.py` 241–242, 287–302). The producing-id order in the snapshot is the alignment key; a check that `last_mask.shape[1] == num_obj` rejects some native states and accepts a shifted mapping.
- Partial deletion drops that id's `v` and, when the bucket becomes empty, its `k`/`s`. A surviving bucket keeps the same `N`, `P`, and nonpermanent `e`/use/life lengths (`kv_memory_store.py` 280–303). `obj_v` is not filtered (`memory_manager.py` 298–307). The first nonpermanent insert in one `add` stores the same `use_cnt`, `life_cnt`, and selection tensor into every bucket that did not already have one (`kv_memory_store.py` 6–16, 131–149). Only use/life are then updated in place (`update_bucket_usage`, 151–162). `perm_end_pt` remains after the bucket dict entry is removed.
- After `update_config`, `core.mem_every` and the manager's `top_k` / frame limits are new, `stagger_ti` is still the original set, and `max_work_tokens` stays at the stored value until the next `add_memory` because `config_stale` only refreshes it there (`inference_core.py` 37–41 and 67–69, `memory_manager.py` 59–75). `clear_memory` builds the replacement manager from `self.cfg` (`inference_core.py` 53–55), which `update_config` does not replace, and it leaves the registry and `last_mask` in place.

Codex's response: no prompt sent (idle). No reply.

## 2026-11-29 01:56 KST · Spot-check of the four stated risks

Re-read `P2_state_inventory.md` against `ec5cdd4` `kv_memory_store.py`, `memory_utils.py` `do_softmax`, `memory_manager.py` `add_memory`/`purge_except`/`_get_mask_by_ids`, `object_summarizer.py`, `object_transformer.py`, and `inference_core.py` `delete_objects`/`update_config`. Codex was idle, so no prompt was sent.

The four risks match the source. `k`/`s`/`v` use length `N`; stored selection and use/life use `N−P` when allocated, and long-term `P` stays 0. Object-slot mass is the soft weight sum, and `use_cnt` adds `affinity.sum` over query pixels (`do_softmax` returns that sum on dim 2). `delete_objects` does not write `last_mask`. `update_config` replaces `mem_every` only; sensory updates test membership in the original `stagger_ti`, while writes test `>= mem_every`.

One inventory correction: the `core.last_mask` row still says `B×O` in current tmp order. That holds for an ordinary segment. After `delete_objects` the channels stay in the pre-delete layout while tmp ids are compacted, and the next read still indexes `tmp−1`.

Codex's response: no prompt sent (idle). No reply.

## 2026-11-29 02:01 KST · Final P2 review: evidence boundary, alias, mask lineage

Reran the documented CPU fixture with `sam2/.venv` Python 2.13.0 and `kv_memory_store.py` SHA-256 `7867920e…`. Codex was idle, so no prompt was sent.

The recorded runtime results match: permanent `P` was 4 and 2 with no counters; after the ordinary write `N` was 6 and 4 and `U` was 2 and 2; `use_cnt[0] is use_cnt[1]` and the same for `life_cnt`; updating bucket 0 made bucket 1's use and life `[[1.0, 1.0]]` and about `[[1.0, 1.0]]`; a new permanent-only store raised `KeyError(0)` on `purge_except([])`. That is KV-class evidence with synthetic `B=1` tokens. Real-video shapes, Small/Base compatibility, and mask lineage stay deferred, as the four P2 documents say.

Two limits of that evidence:

- After the `KeyError`, bucket 0's `k`, `s`, `v`, and bucket entry are already gone and `perm_end_pt[0]` is still 2. The counters and selection were never created. The exception is a partial mutation, which is why it is not a handoff snapshot.
- The same ordinary write also has `e[0] is e[1]`. The published fixture does not record that. The in-place cross-update that motivates the shared-backing rule was measured for use/life. The next `_add_last_dim` cat rebinds one bucket and ends that particular alias.

Mask lineage is static, not part of the fixture. The spec rule matches `delete_objects`: keep the producing ID order, because channel count does not recover the mapping after deletion or delete-and-add. The same channel break also happens when `has_all` is true for a partial known-ID mask (`inference_core.py` 241–242, 287–302), and that path is also unrun. The inventory's `last_mask` row still describes the ordinary `B×O` tmp order.

Codex's response: no prompt sent (idle). No reply.

## 2026-11-29 06:47 KST · Accepted, P2 documents closed

Codex on `w1:p4` is done. No prompt sent.

`P2_진행기록.md` records all three caveats as accepted. The inventory `last_mask` row now uses `B×M×H×W` and states both the deletion and known-ID subset cases. The extended fixture asserts shared `e`, distinct tensors after the next append, and residual `perm_end_pt[0] == 2` after the purge exception. The config note is in the inventory: `update_config` leaves `stagger_ti` and the stored token cap in place, and `clear_memory` rebuilds the manager from `core.cfg`. Real-video Small/Base observation remains deferred. No further caveat from this check.
