# P2 · Proposed Cutie continuation contract

**Status: INFERRED.** This is a proposed interface for a forward stream. The field inventory and the steps of the official core are statically traced; behavioral sufficiency and cross-checkpoint feature alignment await observation. The reference case is a completed, initialized stream with a coherent registry and known frame geometry. The same schema can describe an uninitialized stream, but a partial mutation or failed step is not a valid boundary.

## State dependencies and memory lifecycle

```mermaid
flowchart TD
    F["Base RGB at t+1 → features, query key and selection"] --> A["Per-bucket similarity and top-k affinity"]
    K["LT then working keys and shrinkage"] --> A
    A --> U["Update nonpermanent usage and lifetime if enabled"]
    A --> V["Read LT then working values by external ID"]
    R["Registry, bucket membership and token order"] --> V
    R --> M["Select previous soft mask by tmp index"]
    V --> X["Fuse current pixels, values, sensory and previous mask"]
    M --> X
    F --> X
    H["Per-ID sensory"] --> X
    X --> Q["Object transformer → decoder"]
    O["Per-ID sum and mass across writes"] --> Q
    H --> Q
    T["Live clocks, policy, annotation, end/force flags"] --> D["Staggered sensory update or memory write"]
    Q --> D
    Q --> L["Store internal soft mask after annotation merge"]
    L --> D
    D --> W["Append or prepend KV, add object sum/mass, deep-update sensory"]
    W --> C["FIFO or LT consolidation at capacity"]
    U --> C
    E["Nonpermanent selection and permanent boundary"] --> C
```

| Event | First observable dependency | State after event |
|---|---|---|
| First annotation for an ID | Registry assigns tmp; object joins a new bucket with other IDs first written together. Zero sensory is allocated on first write. | First working write for that bucket is permanent; object summary initialized. Other buckets can simultaneously append a nonpermanent write. |
| Ordinary unannotated read | Fresh target RGB → key/selection. Per bucket, concatenate LT then work in the same order for k/s/v. Compute top-k over positions, update usage if enabled, retrieve values and gather mask/sensory by mapped IDs. | Object sums/mass and KV content persist. last_mask updates after segmentation, staggered sensory may change, raw use/life may change even when no KV write occurs. |
| Scheduled or annotated write | After mask merge and decoder sensory update, _add_memory uses current RGB, pix_feat, soft mask, prior/revised sensory; calls encode_mask and add_memory. | New keys/shrinkage/values, optional selection/counters, cumulative summaries, deep sensory, last_mem_ti. Normal write = ((elapsed≥interval) or mask supplied) and !end. force_permanent independently triggers write, including at end. |
| FIFO / long-term compression | FIFO discards oldest nonpermanent positions. LT threshold uses nonpermanent count against max_work_tokens. Candidate prefix excludes permanent and most recent min_work_tokens. | Per-lane usage picks prototype positions; aggregate value and shrinkage with fresh affinity, remove candidates from work, add synchronized LT bucket. LT eviction also slices by per-lane survivors. Across runs, same index need not mean same selected site. |
| Late annotation and occlusion | Core.step actually calls need_segment = mask absent OR (objects already registered AND not has_all(supplied IDs)). ObjectManager.has_all loops over **supplied** IDs and tests existing membership. | An annotation introducing a new ID can trigger prediction/merge first. A list containing only known IDs passes has_all even if it omits an active ID. Carry input-mask encoding and ID order in the caller manifest. Occlusion alone does not delete a registered ID; its inference and memory scheduling continue. |
| Deletion, re-entry and reset | delete_objects compacts tmp indices and purges KV and sensory. It does not reslice last_mask or filter obj_v. KV.purge_except deletes optional e/use/life by key even when a permanent-only bucket may have no entry yet. clear_memory, clear_non_permanent_memory and clear_sensory_memory reset the clocks but retain different collections. | With deletion or clear between steps, inspect each collection independently. Same ID re-admission may add to a retained summary. Distinguish source behavior from a proposed repair. A CPU call on a permanent-only LT-enabled work store raised KeyError(0) during purge. A purge exception is a failed mutation, not a snapshot. Do not silently remove residuals or invent channels, zero sensory, or a chronological cursor. |
| Returned frame | Standard return unpads and may resize; output_prob_to_mask emits external IDs. Empty idx-mask path can return early after incrementing curr_ti and deleting cache. | Internal soft mask has padded geometry. A background-only return is insufficient evidence of an initialized stream or completed memory write. |

Lifecycle sources are [InferenceCore.step/delete_objects/clear_*](https://github.com/hkchengrex/Cutie/blob/ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a/cutie/inference/inference_core.py), [ObjectManager.has_all](https://github.com/hkchengrex/Cutie/blob/ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a/cutie/inference/object_manager.py), [MemoryManager.read/add_memory/purge_except/compress_features](https://github.com/hkchengrex/Cutie/blob/ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a/cutie/inference/memory_manager.py) and [KeyValueMemoryStore.add/sieve_by_range/purge_except](https://github.com/hkchengrex/Cutie/blob/ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a/cutie/inference/kv_memory_store.py). The literal has_all predicate refines P1's shorthand about partial annotations.

## Provisional disposition

| Class | What follows the stream | What can be concluded |
|---|---|---|
| Candidate representation translation | Working k/s/v and stored e; LT prototypes k/s/v; paired object sums and mass; recurrent sensory | All can be transported from source memory without replay. Identity copy is the first comparison for each. Necessity, direction and learnability of any adjustment are unverified. |
| Direct metadata and source outputs | Ordered object registry and history, poke counts, bucket topology/allocators/boundaries, clocks and live schedule, raw use/life; last_mask as an object-indexed **prediction** | Copy counts with their tokens, even though usage depends on past Small affinity. Preserve mask probabilities with ID and geometry. Neither mask nor usage should be interpreted as Base-native history. |
| Reconstructable | Registry dictionaries from ordered records; normalized usage from both counters; normalized object summaries from sum and mass; capacities from clean live policy and known grid; target-local refs, next-frame features and positional cache | Derived values need no previous RGB. Future RGB is an ordinary next-frame input. Reconstruct clean derived state only when preconditions hold. |
| Unnecessary / unavailable | Old image cache, transient query/affinity/readouts, debug aux, prior display mask, source weights and buffers | Drop transient data in forward-only continuation. Discarded uncompressed positions, exact historical Base features, and individual contributors to an accumulated summary generally cannot be recovered from the retained state. |
| Experimental questions | Relative fidelity of direct copy per group, effect of preserving source usage and soft masks, LT pruning path dependence, object slot alignment | Test at first read, next write and next eviction separately. Divergence from Base-only does not by itself identify a broken import or a need for a Translator. |

The SAM2 v1.1 contract exports per-object frame records, regenerates target positional encodings and excludes source masks from predictor history. Cutie explicitly consumes the previous soft mask and holds bucketed tokens and a recurrent map. Only the principles of fresh target ownership, explicit identity and same-model controls carry over. [SAM2 contract](../test7/docs/design/small_base_state_io_contract.md) · [canonicalize_sam2_inference_state / inject_sam2_canonical_state](../test7/src/vos_memory_inspector/sam2_state.py)

## Extraction and injection interfaces

Proposed signatures describe data ownership and errors. No callable implementation exists in P2.

```text
extract_state(source_core, completed_input_cursor, boundary_context) -> Snapshot
validate_snapshot(snapshot, target_model, effective_target_policy) -> ValidationReport
inject_state(fresh_target_core, validated_snapshot, candidate_policy) -> ReadyCore
ReadyCore.step(next_rgb, next_annotation_if_any, next_step_flags) -> normal Cutie output
```

**Snapshot fields**

- Header: schema version, Cutie commit, model/config and checkpoint identifiers for reproducibility, effective dtype/autocast and preprocessing policy, single/multi-object mode, flip layout, padded internal dimensions and independent input cursor, completed-step and intervention provenance. The cursor and last-mask channel IDs at the moment of production are caller/observer metadata; Cutie does not store an immutable channel-label vector with last_mask.
- Registry: ordered (tmp, external ID, poke_count), historical IDs, last-mask-producing ID order. Stream: curr_ti, last_mem_ti, live mem_every/stagger_ti, flags and effective caps, engaged/stale, optional initialized dimensions/capacities.
- work and optional long: store flags, allocator, bucket list, ordered member IDs, P; k/s per bucket, v per member, optional e/use/life. Keep each bank independent; preserve absent versus present-empty tensors and maps. No implicit frame-ID array for prototypes.
- Object memory: keyed sensory maps and complete obj_v entries, including residual inactive entries when describing actual source state. Previous output: internal last_mask or explicit absence. Attach actual shape, dtype and original device to each tensor; contiguous independent CPU snapshot storage is a proposed portable representation. Device string is provenance.
- Explicit omissions: caller-managed input stream remains positioned at next input; model weights, buffers, module instances, external UI state, old cached features and debug outputs never enter payload.

**Export and validation.** Quiesce after successful step and before concurrent mutation, including reads that increment counters. Copy detached tensors into independent storage; detach or same-device to() alone does not ensure isolation. Isolation from the live producer is required, but internal mutable aliases can be observable. Record storage identity, offset, shape and stride for overlapping mutable fields, or encode reference groups. In the CPU KV probe two buckets shared the same use_cnt and life_cnt tensors. Clone one backing per shared mutable group inside each isolated snapshot/target, or explicitly reject the layout if preservation is unsupported. Independent field-by-field clones silently change future source behavior. Deep-copy nested metadata. Validate before publishing snapshot. Record whether intervening commands changed registry or clocks. If mask lineage is unavailable after a deletion, report ambiguity; channel count alone cannot prove the mapping after delete-and-add. For example, if active IDs [11,22] generated the previous mask and 11 was deleted, the native reader indexes channel 0 for surviving ID 22. A semantic repair that selects channel 1 changes native continuation. Report this as an unsupported coherent handoff or retain it as an explicitly labeled native-behavior control. Do not silently repair it. Retain evidence even when a snapshot is ineligible for a normal handoff.

| Invariant before target mutation | Failure to report |
|---|---|
| Supported revision, supplied checkpoint family, matched effective stream policy, geometry and lane order. Validate stored dtype per field and planned placement; exact preservation for initial controls. | Source/Base encoder widths may differ as expected. Reject incompatible consumer channels/geometry, silent casts, or interpreting flip lanes as different videos. |
| In initialized normal state active tmp IDs are contiguous 1..O, order agrees across registry views, work membership partitions active external IDs. LT IDs and value members agree with matching work buckets when present. New work bucket IDs cannot collide with allocator. | Reject duplicates, orphan v, absent active sensory/summary for enabled modes, or stale mask provenance. Distinguish inactive obj_v residue from active membership. |
| Per bank/bucket 0≤P≤N; k/s and every member's v have N aligned columns; work e and counts have U when required and U>0. Preserve empty/absent conventions for U=0. LT P=0, no e; counters conditional. | Reject a permutation applied to only one member, using whole-bank lengths for counters, invented LT fields, or dropping a required statistic. Structural checks cannot detect every equal-shape permutation; same-model probes must test this. |
| Enabled object summaries have 16 paired 256+1 slots with finite nonnegative mass. Sensory B and grid agree with internal geometry, previous mask and ID provenance. Counters finite with positive stored lifetime where nonempty. Preserve stale flags, stored limits and actual enabled features. | Reject missing mass, ambiguous masks and partial writes. Record empty/uninitialized/cleared states distinctly; unsupported post-intervention states require their own reference before accepting them. |
| Fresh target owns Base network, buffers, caches, registry and empty stores. Target phase and input cursor are verified before commit. | No injection into a live dirty core or in-place mutation of source. A rejected import leaves both source and target usable in their pre-import state. |

**Injection order.** Validate, stage in a fresh private core, reconstruct one target registry shared by core and manager, materialize each bank and ID-keyed tensor on its intended compute device, restore clocks/geometry/effective policy and previous mask, and verify the graph and field invariants. Publish only after all checks pass. Do not use add_memory or step to populate historical entries: both change state as a side effect. Preserve Base model weights and target-owned buffers. On retry, reuse the immutable snapshot with a fresh target; never append it twice. Release source only after successful acceptance. The first target step consumes input t+1, generates Base features on that frame and increments curr_ti once. No historical RGB, masks, or offline Base features enter this procedure.

**Validation status.** Direct copying is a proposed baseline; structural compatibility was checked by following both configurations through the common implementation. Runtime importability, restored per-frame equivalence, device/precision behavior and accuracy remain **DEFERRED TO P3**. [Inventory and source index](P2_state_inventory.md) · [Validation plan](P2_validation_plan.md)
