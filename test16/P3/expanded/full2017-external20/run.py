"""Extend the P3 matched FIFO experiment to indexed-mask VOS datasets."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from cutie.inference.inference_core import InferenceCore
from cross_model_pilot import address_overlap, aligned_fields, metrics, score
from same_model_pilot import compare, load_model, traced_step
from handoff import extract_state, inject_state, state_tree, REVISION

METHODS_PRIMARY = ("small", "base", "restore_small", "restore_base")
GROUPS = ("direct", "replay", "mask", "oracle_kv", "oracle_address", "oracle_value",
          "oracle_sensory", "oracle_summary", "oracle_mask", "zero_value",
          "zero_sensory", "zero_summary", "zero_mask", "restore_small", "restore_base")


def rgb(path):
    with Image.open(path) as im:
        return torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1).cuda().float().div_(255)


def mask(path, binary):
    with Image.open(path) as im:
        a = np.array(im)
    if a.ndim != 2:
        raise ValueError(f"Expected indexed labels at {path}")
    return (a > 0).astype(np.uint8) if binary else a


def timed(fn):
    torch.cuda.synchronize()
    initial = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, dict(ms=1000*(time.perf_counter()-start),
                        extra_peak_bytes=torch.cuda.max_memory_allocated()-initial)


def score_frame(t, path, ann, ids, pred, binary):
    gt = mask(ann/(path.stem+".png"), binary)
    if gt.shape != pred.shape:
        raise ValueError(f"Size differs at {path}")
    return dict(t=t, frame=path.stem, scores=score(pred, gt, ids),
                present=[i for i in ids if np.any(gt == i)],
                label_hash=hashlib.sha256(pred.tobytes()).hexdigest())


def evaluate(method, core, paths, ann, ids, cut, binary, first_ref):
    # Keep memory bounded and score native-resolution masks while CUDA advances.
    frames, pending = [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for t in range(cut+1, len(paths)):
            frame = rgb(paths[t])
            if t == cut+1:
                traced, first_time = timed(lambda: traced_step(core, frame, end=t == len(paths)-1))
                pred = traced["mask"]
                read = metrics(traced["readout"], first_ref["readout"])
                if method in ("replay", "restore_small", "restore_base"):
                    delta = {}
                    compare(first_ref, traced, delta)
                    if delta:
                        raise ValueError(f"{method}: first post-cut internal outputs differ: {delta}")
            else:
                pred = core.output_prob_to_mask(core.step(frame, end=t == len(paths)-1))
            labels = pred.cpu().numpy().astype(np.int32)
            pending.append(pool.submit(score_frame, t, paths[t], ann, ids, labels, binary))
            if len(pending) >= 4:
                frames.append(pending.pop(0).result())
        frames.extend(f.result() for f in pending)
    return dict(first_time=first_time, first_read=read, frames=frames)


def query_rgb(frame, limit):
    h, w = frame.shape[-2:]
    if limit <= 0 or min(h, w) <= limit:
        return frame
    scale = limit/min(h, w)
    return torch.nn.functional.interpolate(frame[None], size=(int(h*scale), int(w*scale)),
                                           mode="bilinear", align_corners=False)[0]


def prefix(model, cfg, frames, prompt, ids, save_hard=False):
    core = InferenceCore(model, cfg)
    history = []
    for i, frame in enumerate(frames):
        prob = core.step(frame, prompt if i == 0 else None, ids if i == 0 else None)
        if save_hard:
            history.append(core.output_prob_to_mask(prob))
    return core, history


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False)+"\n")
    tmp.replace(path)


def case(args, nets, cfgs, video, cut):
    folder = args.out/args.dataset/video/f"t{cut}"
    folder.mkdir(parents=True, exist_ok=True)
    methods = (*METHODS_PRIMARY, *GROUPS[:-2])
    if all((folder/(method+".json")).is_file() for method in ("case", *methods)):
        return
    print(args.dataset, video, cut, "started", flush=True)
    paths = sorted((args.rgb/video).glob("*.jpg"), key=lambda p: int(p.stem))
    ann = args.ann/video
    if len(paths) <= cut+1 or {p.stem for p in paths} != {p.stem for p in ann.glob("*.png")}:
        raise ValueError(f"Incomplete paired sequence {video}")
    binary = args.dataset.startswith("d16")
    first = mask(ann/(paths[0].stem+".png"), binary)
    ids = [int(o) for o in np.unique(first) if o not in (0,255)]
    if not ids:
        raise ValueError(f"No first-frame objects in {video}")
    first[first == 255] = 0
    prompt = torch.from_numpy(first.astype(np.int64)).cuda()
    frames = [rgb(p) for p in paths[:cut+1]]
    s, history = prefix(nets["small"], cfgs["small"], frames, prompt, ids, True)
    b, _ = prefix(nets["base"], cfgs["base"], frames, prompt, ids)
    ref = {"small": s, "base": b}
    archives = {}
    times = {}
    for name, core in ref.items():
        archives[name], times[name] = timed(lambda: extract_state(core, mask_ids=ids, cursor=cut))
    key = s.memory.work_mem
    native = b.memory.work_mem
    assert key.buckets == native.buckets and dict(key.perm_end_pt) == dict(native.perm_end_pt)
    anchors = {o:max((t for t,h in enumerate(history) if torch.any(h == o)), default=0) for o in ids}
    grouped = {}
    for o,t in anchors.items():
        grouped.setdefault(t, []).append(o)

    def construct(method):
        if method == "replay":
            return prefix(nets["base"], cfgs["base"], frames, prompt, ids)[0]
        if method == "mask":
            core = InferenceCore(nets["base"], cfgs["base"])
            core.step(frames[0], prompt, ids)
            for t in sorted(grouped):
                if t:
                    core.curr_ti = t-1
                    core.step(frames[t], history[t], ids)
            core.curr_ti = cut
            return core
        size = "small" if method == "restore_small" else "base"
        source = size if method.startswith("restore_") else "small"
        core = inject_state(archives[source], nets[size], cfgs[size])
        if method.startswith("restore_"):
            delta = {}
            compare(state_tree(core, ids, cut), state_tree(ref[source], ids, cut), delta)
            if delta:
                raise ValueError(f"Same-model mismatch at import: {delta}")
        if method.startswith("oracle_"):
            group = method.removeprefix("oracle_")
            for field in {"kv":("k","s","v"), "address":("k","s"), "value":("v",)}.get(group, ()):
                setattr(core.memory.work_mem, field, {k:v.clone() for k,v in getattr(native,field).items()})
            if group in ("sensory","summary"):
                attr = "sensory" if group == "sensory" else "obj_v"
                setattr(core.memory, attr, {k:v.clone() for k,v in getattr(b.memory,attr).items()})
            if group == "mask":
                core.last_mask = b.last_mask.clone()
        if method.startswith("zero_"):
            group = method.removeprefix("zero_")
            tensors = {"value":core.memory.work_mem.v.values(), "summary":core.memory.obj_v.values(),
                       "sensory":core.memory.sensory.values(), "mask":[core.last_mask]}[group]
            for v in tensors:
                v.zero_()
        return core

    first_rgb = rgb(paths[cut+1])
    refs = {}
    for size in ref:
        control, _ = prefix(nets[size], cfgs[size], frames, prompt, ids)
        refs[size] = traced_step(control, first_rgb, end=cut+2 == len(paths))
        del control
    if not (folder/"case.json").exists():
        targets = dict(aligned_fields(b,ids))
        save(folder/"case.json", dict(dataset=args.dataset, video=video, cut=cut, first_files=[p.name for p in paths[:cut+1]],
             frame_count=len(paths), ids=ids, last_visible=anchors, dimensions=list(first.shape), export=times,
             bytes={k:len(v.data) for k,v in archives.items()}, clocks=[s.curr_ti,s.last_mem_ti],
             representation={k:metrics(v,targets[k]) for k,v in aligned_fields(s,ids)},
             overlap=address_overlap(nets["base"], query_rgb(first_rgb,cfgs["base"].max_internal_size),
                                     key,native,cfgs["base"].top_k),
             cutie=REVISION, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
             seed=0, gpu_uuid=os.environ["P3_GPU0_UUID"], max_internal_size=cfgs["base"].max_internal_size))
    # Keep both original prefixes untouched for the oracles. Use independent native controls.
    for method in methods:
        dest = folder/(method+".json")
        if dest.exists():
            continue
        size = "small" if method in ("small","restore_small") else "base"
        if method in ref:
            core, _ = prefix(nets[size], cfgs[size], frames, prompt, ids)
            timing = None
        else:
            core, timing = timed(lambda: construct(method))
        result = evaluate(method,core,paths,ann,ids,cut,binary,refs[size])
        if method in ("replay","restore_small","restore_base"):
            control = json.loads((folder/(size+".json")).read_text())
            if [f["label_hash"] for f in control["frames"]] != [f["label_hash"] for f in result["frames"]]:
                raise ValueError(f"{method}: suffix differs from {size}")
        result["switch"] = timing
        save(dest,result)
        del core
        print(args.dataset, video, cut, method, "saved", flush=True)
    print(args.dataset,video,cut,"complete",flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for name in ("config","weights","rgb","ann","out","list"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--dataset",required=True)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    args=p.parse_args()
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    if os.environ.get("CUDA_VISIBLE_DEVICES") != os.environ["P3_GPU0_UUID"] or torch.cuda.device_count() != 1:
        raise RuntimeError("Full P3 must expose only physical GPU0")
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    nets, cfgs = {}, {}
    for size in ("small","base"):
        nets[size], cfgs[size] = load_model(size,args)
        if args.dataset in ("lvos","m3vos"):
            cfgs[size].max_internal_size = 480
    names=args.list.read_text().splitlines()
    for video in names[args.shard::args.shards]:
        for cut in (4,5):
            case(args,nets,cfgs,video,cut)


if __name__ == "__main__":
    main()
