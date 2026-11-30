"""Matched FIFO baselines and offline diagnostic interventions for the approved DAVIS pilot."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from cutie.inference.inference_core import InferenceCore
from cutie.model.utils.memory_utils import get_similarity
from cutie.utils.tensor_utils import pad_divide_by
from davis2017_metrics import db_eval_boundary, db_eval_iou
from handoff import extract_state, inject_state
from same_model_pilot import load_model, read_frame, traced_step


def metrics(candidate, reference):
    x, y = candidate.flatten().double(), reference.flatten().double()
    mse = (x-y).square().mean()
    energy = y.square().mean()
    variance = y.var(unbiased=False)
    return dict(mse=mse.item(), nmse=(mse/energy).item() if energy else None,
                r2=(1-mse/variance).item() if variance else None,
                cosine=torch.nn.functional.cosine_similarity(x, y, dim=0).item(),
                source_mean=x.mean().item(), target_mean=y.mean().item(),
                source_std=x.std(unbiased=False).item(), target_std=y.std(unbiased=False).item())


def aligned_fields(core, ids):
    bank = core.memory.work_mem
    for b, group in bank.buckets.items():
        yield f"key.{b}", bank.k[b]
        yield f"shrinkage.{b}", bank.s[b]
        for o in group:
            yield f"value.{o}", bank.v[o]
    for o in ids:
        yield f"sensory.{o}", core.memory.sensory[o]
        # Slot-index comparisons describe configured positions; semantics can differ.
        yield f"summary_sum.{o}", core.memory.obj_v[o][..., :-1]
        yield f"summary_mass.{o}", core.memory.obj_v[o][..., -1:]
    yield "last_mask", core.last_mask


def prefix(model, cfg, frames, prompt, ids):
    core = InferenceCore(model, cfg)
    for t, frame in enumerate(frames):
        prob = core.step(frame, prompt if t == 0 else None, ids if t == 0 else None)
    return core, core.output_prob_to_mask(prob)


def score(label, truth, ids):
    return {o: [float(db_eval_iou(truth == o, label == o, truth == 255)),
                float(db_eval_boundary(truth == o, label == o, truth == 255))]
            for o in ids}


def address_overlap(network, rgb, source_bank, native_bank, top_k):
    # Identical uncompressed FIFO grids and write times give token indices
    # the same frame/position meaning across the two models.
    padded, _ = pad_divide_by(rgb, 16)
    scales, _ = network.encode_image(padded.unsqueeze(0))
    query, _, selection = network.transform_key(scales[0])
    result = {}
    for bucket in source_bank.buckets:
        indices = []
        for bank in (source_bank, native_bank):
            scores = get_similarity(bank.k[bucket], bank.s[bucket], query, selection)
            indices.append(scores.topk(top_k, dim=1).indices)
        common = (indices[0].unsqueeze(2) == indices[1].unsqueeze(1)).any(dim=2)
        result[bucket] = {"mean_fraction_retained": common.float().mean().item(),
                          "query_positions": query.shape[-2] * query.shape[-1],
                          "top_k": top_k, "stored_tokens": source_bank.size(bucket)}
    return result


def case(small, base, scfg, bcfg, root, video, cut, extended=False):
    imgs = sorted((root/"JPEGImages/480p"/video).glob("[0-9]*.jpg"))
    ann = root/"Annotations/480p"/video
    with Image.open(ann/"00000.png") as im:
        prompt = torch.as_tensor(np.asarray(im).copy(), device="cuda", dtype=torch.long)
    ids = [int(x) for x in prompt.unique().tolist() if x != 0]
    assert 255 not in ids
    prefix_rgb = [read_frame(p) for p in imgs[:cut+1]]
    source, hard = prefix(small, scfg, prefix_rgb, prompt, ids)
    native, _ = prefix(base, bcfg, prefix_rgb, prompt, ids)
    left, right = source.memory.work_mem, native.memory.work_mem
    assert left.buckets == right.buckets and dict(left.perm_end_pt) == dict(right.perm_end_pt)
    sf, bf = dict(aligned_fields(source, ids)), dict(aligned_fields(native, ids))
    representation = {name: metrics(x, bf[name]) for name, x in sf.items()}
    clocks = {name: int(getattr(source, name)) for name in ("curr_ti", "last_mem_ti")}
    def measure(fn):
        torch.cuda.synchronize()
        start_bytes = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        return result, dict(ms=(time.perf_counter()-start)*1000,
                            extra_peak_bytes=torch.cuda.max_memory_allocated()-start_bytes)
    snap, export = measure(lambda: extract_state(source, mask_ids=ids, cursor=cut))
    direct, load = measure(lambda: inject_state(snap, base, bcfg))
    (replay, _), replay_time = measure(lambda: prefix(base, bcfg, prefix_rgb, prompt, ids))

    # For these two short prefixes the cut frame must be the last visible frame
    # for every object. Only Small predictions determine visibility.
    if not all(torch.any(hard == o).item() for o in ids):
        raise ValueError("Cut is not a shared last-visible frame; select anchors per object")
    def mask_restart():
        core = InferenceCore(base, bcfg)
        core.step(prefix_rgb[0], prompt, ids)
        core.step(prefix_rgb[-1], hard, ids)
        # Align next external-frame clock. Last anchor was written at the cut.
        core.curr_ti = core.last_mem_ti = cut
        return core
    mask_core, mask_time = measure(mask_restart)
    cores = dict(small=source, base=native, replay=replay, mask=mask_core, direct=direct)
    # Each oracle gets its own independent source snapshot and an isolated copy
    # of the group from the Base prefix. Oracle information is offline only.
    for group in ("kv", "sensory", "summary", "mask"):
        oracle = inject_state(snap, base, bcfg)
        if group == "kv":
            for field in ("k", "s", "v"):
                setattr(oracle.memory.work_mem, field,
                        {k: v.clone() for k, v in getattr(right, field).items()})
        elif group == "sensory":
            oracle.memory.sensory = {o: v.clone() for o, v in native.memory.sensory.items()}
        elif group == "summary":
            oracle.memory.obj_v = {o: v.clone() for o, v in native.memory.obj_v.items()}
        else:
            oracle.last_mask = native.last_mask.clone()
        cores["oracle_"+group] = oracle
    overlap = {}
    if extended:
        overlap = address_overlap(base, read_frame(imgs[cut+1]), left, right, bcfg.top_k)
        # Address and value substitutions are valid diagnostics only because
        # each FIFO position denotes the same frame/site in both snapshots.
        for group, fields in (("address", ("k", "s")), ("value", ("v",))):
            oracle = inject_state(snap, base, bcfg)
            for field in fields:
                setattr(oracle.memory.work_mem, field,
                        {k: v.clone() for k, v in getattr(right, field).items()})
            cores["oracle_"+group] = oracle
        for group in ("value", "sensory", "summary", "mask"):
            reset = inject_state(snap, base, bcfg)
            if group == "mask":
                reset.last_mask.zero_()
            else:
                tensors = {"value": reset.memory.work_mem.v, "sensory": reset.memory.sensory,
                           "summary": reset.memory.obj_v}[group]
                for tensor in tensors.values():
                    tensor.zero_()
            cores["zero_"+group] = reset
    del prefix_rgb, sf, bf
    rows = []
    first_read = {}
    first_step_time = {}
    for t in range(cut+1, len(imgs)):
        rgb = read_frame(imgs[t])
        predictions = {}
        base_read = None
        for method, core in cores.items():
            if t == cut+1:
                result, first_step_time[method] = measure(lambda: traced_step(core, rgb))
                if method == "base":
                    base_read = result["readout"]
                if method in ("direct", "replay") and base_read is not None:
                    first_read[method] = metrics(result["readout"], base_read)
                pred = result["mask"]
            else:
                pred = core.output_prob_to_mask(core.step(rgb, end=t == len(imgs)-1))
            predictions[method] = pred.cpu().numpy()
        if not np.array_equal(predictions["base"], predictions["replay"]):
            raise ValueError(f"Base full replay label mismatch at {t}")
        # Ground truth is opened only after all methods emitted predictions.
        with Image.open(ann/f"{t:05}.png") as im:
            truth = np.asarray(im).copy()
        rows.append(dict(t=t, methods={m: score(y, truth, ids) for m, y in predictions.items()}))
    return dict(video=video, cut=cut, ids=ids, clocks=clocks, representation=representation,
                address_overlap=overlap,
                bytes=len(snap.data), export=export, inject=load, replay=replay_time,
                mask_restart=mask_time, first_step=first_step_time, first_read=first_read, frames=rows)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for name in ("config","weights","davis","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--extended", action="store_true", help="Include feature resets and address/value diagnostics")
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    small, scfg = load_model("small",args)
    base, bcfg = load_model("base",args)
    for video in ("blackswan","bmx-trees"):
        for cut in (4,5):
            data=case(small,base,scfg,bcfg,args.davis,video,cut,args.extended)
            (args.out/f"{video}-t{cut}.json").write_text(json.dumps(data,allow_nan=False)+"\n")
            print(video,cut,flush=True)


if __name__ == "__main__":
    main()
