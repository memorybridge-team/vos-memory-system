"""Forward-only Cutie pilot snapshots. No source weights or past frames."""
import io
from collections import defaultdict
from dataclasses import dataclass

import torch


REVISION = "ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a"
CORE_POLICY = ("mem_every", "chunk_size", "save_aux", "max_internal_size", "flip_aug")
MEM_POLICY = ("sensory_dim", "top_k", "chunk_size", "save_aux", "use_long_term",
              "count_long_term_usage", "max_mem_frames", "min_mem_frames",
              "num_prototypes", "max_long_tokens", "buffer_tokens")
MEM_STATE = ("sensory", "obj_v", "CK", "CV", "H", "W", "HW", "max_work_tokens",
             "min_work_tokens", "config_stale", "engaged")
BANK_FIELDS = ("global_bucket_id", "buckets", "k", "s", "v", "e", "use_cnt", "life_cnt",
               "save_selection", "save_usage")


def fields(owner, names):
    return {name: getattr(owner, name) for name in names if hasattr(owner, name)}


def policy(core):
    return {
        "core": fields(core, CORE_POLICY),
        "memory": fields(core.memory, MEM_POLICY),
        "stagger": sorted(map(int, core.stagger_ti)),
        "single_object": core.network.single_object,
        "queries": int(core.cfg.model.object_transformer.num_queries),
        "blocks": int(core.cfg.model.object_transformer.num_blocks),
        "key_value": (core.network.key_dim, core.network.value_dim),
    }


def bank_state(bank):
    state = fields(bank, BANK_FIELDS)
    state["perm_end_pt"] = dict(bank.perm_end_pt)
    return state


@dataclass(frozen=True)
class Snapshot:
    data: bytes


def state_tree(core, mask_ids, cursor):
    """Read-only view for immediate serialization or synchronous comparison."""
    memory = core.memory
    manager = core.object_manager
    ordered = [(i, obj.id, obj.poke_count) for i, obj in manager.tmp_id_to_obj.items()]
    if cursor != core.curr_ti:
        raise ValueError("Pilot uses contiguous inputs starting at zero")
    return {
        "revision": REVISION, "policy": policy(core), "cursor": cursor,
        "curr_ti": core.curr_ti, "last_mem_ti": core.last_mem_ti,
        "objects": ordered, "history": list(manager.all_historical_object_ids),
        "mask_ids": list(mask_ids), "last_mask": core.last_mask,
        "memory": fields(memory, MEM_STATE), "work": bank_state(memory.work_mem),
        "long": bank_state(memory.long_mem) if memory.use_long_term else None,
    }


def validate(state):
    if state["revision"] != REVISION:
        raise ValueError("Unsupported Cutie revision")
    ids = [obj for _, obj, _ in state["objects"]]
    if ([i for i, _, _ in state["objects"]] != list(range(1, len(ids) + 1))
            or len(set(ids)) != len(ids) or state["mask_ids"] != ids
            or not set(ids).issubset(state["history"])):
        raise ValueError("Incoherent object registry or previous-mask lineage")
    if state["cursor"] != state["curr_ti"] or not 0 <= state["last_mem_ti"] <= state["curr_ti"]:
        raise ValueError("Invalid frame clocks for initialized forward stream")
    mem = state["memory"]
    if not mem["engaged"] or not ids or mem["config_stale"]:
        raise ValueError("Pilot requires an initialized, stable configuration")
    b = 2 if state["policy"]["core"]["flip_aug"] else 1
    h, w = mem["H"], mem["W"]
    if (mem["CK"], mem["CV"], mem["HW"]) != (64, 256, h*w):
        raise ValueError("Invalid memory geometry")
    def check(tensor, shape):
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape or not tensor.is_floating_point():
            raise ValueError(f"Expected floating tensor with shape {shape}")
    check(state["last_mask"], (b, len(ids), h*16, w*16))
    if set(mem["sensory"]) != set(ids) or not set(ids).issubset(mem["obj_v"]):
        raise ValueError("Incomplete active object memory")
    for obj in ids:
        check(mem["sensory"][obj], (b, 256, h, w))
    for tensor in mem["obj_v"].values():
        check(tensor, (b, 16, 257))
    work = state["work"]
    settings = state["policy"]["memory"]
    if (state["long"] is not None) != settings["use_long_term"]:
        raise ValueError("LT mode mismatch")
    for kind in ("work", "long"):
        bank = state[kind]
        if bank is None:
            continue
        buckets = bank["buckets"]
        members = [obj for group in buckets.values() for obj in group]
        if (len(members) != len(set(members)) or set(members) != set(bank["v"])
                or set(buckets) != set(bank["k"]) or set(buckets) != set(bank["s"])):
            raise ValueError("Invalid KV topology")
        if kind == "work" and (set(members) != set(ids) or bank["global_bucket_id"] <= max(buckets, default=-1)):
            raise ValueError("Invalid working allocator or membership")
        selection = kind == "work" and settings["use_long_term"]
        usage = selection if kind == "work" else settings["count_long_term_usage"]
        if bank["save_selection"] != selection or bank["save_usage"] != usage:
            raise ValueError("Unexpected store flags")
        for field, enabled in (("e", selection), ("use_cnt", usage), ("life_cnt", usage)):
            if (field in bank) != enabled or (enabled and not set(bank[field]).issubset(buckets)):
                raise ValueError(f"Inconsistent {field} store")
        for bucket, group in buckets.items():
            if not group or (kind == "long" and group != work["buckets"].get(bucket)):
                raise ValueError("Invalid bucket membership")
            n = bank["k"][bucket].shape[-1]
            p = bank["perm_end_pt"].get(bucket, 0)
            if not 0 <= p <= n or (kind == "long" and p != 0):
                raise ValueError("Invalid permanent prefix")
            check(bank["k"][bucket], (b, 64, n))
            check(bank["s"][bucket], (b, 1, n))
            for obj in group:
                check(bank["v"][obj], (b, 256, n))
            for field in ("e", "use_cnt", "life_cnt"):
                if field in bank and (n > p or bucket in bank[field]):
                    tensor = bank[field][bucket]
                    check(tensor, (b, 64, n-p) if field == "e" else (b, n-p))
                    if field != "e" and tensor.dtype != torch.float32:
                        raise ValueError("Usage/lifetime must be float32")


def extract_state(core, *, mask_ids, cursor):
    state = state_tree(core, mask_ids, cursor)
    validate(state)
    encoded = io.BytesIO()
    # One archive preserves shared storage and object references across all buckets.
    torch.save(state, encoded)
    return Snapshot(encoded.getvalue())


def inject_state(snapshot, network, cfg):
    """Return a newly staged core. The source and existing target are never mutated."""
    from cutie.inference.inference_core import InferenceCore
    from cutie.inference.object_info import ObjectInfo

    target = InferenceCore(network, cfg)
    state = torch.load(io.BytesIO(snapshot.data), map_location=network.device, weights_only=True)
    validate(state)
    if state["policy"] != policy(target):
        raise ValueError("Source stream policy differs from target")
    manager = target.object_manager
    for index, obj_id, misses in state["objects"]:
        obj = ObjectInfo(obj_id)
        obj.poke_count = misses
        manager.obj_to_tmp_id[obj] = index
        manager.tmp_id_to_obj[index] = obj
        manager.obj_id_to_obj[obj_id] = obj
    manager.all_historical_object_ids = state["history"]
    for name, value in state["memory"].items():
        setattr(target.memory, name, value)
    for kind, attr in (("work", "work_mem"), ("long", "long_mem")):
        if state[kind] is not None:
            bank = getattr(target.memory, attr)
            for name, value in state[kind].items():
                setattr(bank, name, defaultdict(int, value) if name == "perm_end_pt" else value)
    target.curr_ti = state["curr_ti"]
    target.last_mem_ti = state["last_mem_ti"]
    target.last_mask = state["last_mask"]
    return target
