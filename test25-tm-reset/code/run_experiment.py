"""Temporal-memory reset experiment for SAM 2.1 Base+.

Condition KEEP : propagate the whole video from the frame-0 GT mask.
Condition CLEAR: propagate the first 50% normally, then call the official
                 predictor.reset_state(), re-prompt with the model's OWN predicted
                 mask of the frame just before the reset, and keep propagating.

Everything else (weights, config, frames, offload flags, autocast) is identical.
Per-frame, per-object J and F come from the official SAM 2 Evaluator
(sav_dataset/utils/sav_benchmark.py), fed one frame at a time.

Output: <out>/per_frame.csv (appended per video, resumable) and <out>/videos.csv.
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

from sam2.build_sam import build_sam2_video_predictor
from sav_dataset.utils.sav_benchmark import Evaluator

CFG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
CKPT = "/workspace/j700qtcgrg/CMMT/checkpoints/sam2.1_hiera_base_plus.pt"
D = "/workspace/j700qtcgrg/CMMT/data"
DATASETS = {
    "PUMaVOS": (f"{D}/PUMaVOS/extracted/PUBLIC_PUMaVOS/JPEGImages", f"{D}/PUMaVOS/extracted/PUBLIC_PUMaVOS/Annotations"),
    "M3-VOS": (f"{D}/M3VOS-manual/data/JPEGImages", f"{D}/M3VOS-manual/data/Annotations"),
    "LVOS": (f"{D}/LVOSv2/extracted/valid/JPEGImages", f"{D}/LVOSv2/extracted/valid/Annotations"),
    "MOSE-train": (f"{D}/MOSEv2/extracted/train/JPEGImages", f"{D}/MOSEv2/extracted/train/Annotations"),
    "VOST": ("/workspace/j700qtcgrg/datasets/VOST/extracted/VOST/JPEGImages", "/workspace/j700qtcgrg/datasets/VOST/extracted/VOST/Annotations"),
}
MIN_FRAMES, MAX_FRAMES = 60, 1000
RESET_FRAC = 0.5


def stems(d):
    return sorted(os.path.splitext(f)[0] for f in os.listdir(d) if f.lower().endswith(".jpg"))


def load_gt(path):
    a = np.array(Image.open(path)).astype(np.uint8)
    if a.ndim == 3:
        a = a[..., 0]
    if set(np.unique(a).tolist()) <= {0, 255}:
        a = (a > 0).astype(np.uint8)
    return a


def select_videos(name, n, max_frames=MAX_FRAMES):
    jpg, ann = DATASETS[name]
    ok = []
    for v in sorted(os.listdir(jpg)):
        if v.startswith(".") or not os.path.isdir(f"{jpg}/{v}"):
            continue
        s = stems(f"{jpg}/{v}")
        if not (MIN_FRAMES <= len(s) <= max_frames):
            continue
        p0 = f"{ann}/{v}/{s[0]}.png"
        if not os.path.exists(p0) or load_gt(p0).max() == 0:
            continue
        if not all(os.path.exists(f"{ann}/{v}/{x}.png") for x in s):
            continue
        ok.append(v)
    idx = np.linspace(0, len(ok) - 1, n).round().astype(int)
    return [ok[i] for i in sorted(set(idx))], len(ok)


def stage(name, v, root):
    """Symlink frames as 000000.jpg... (SAM 2 needs integer frame names)."""
    jpg, _ = DATASETS[name]
    d = f"{root}/{name}__{v}"
    os.makedirs(d, exist_ok=True)
    for i, s in enumerate(stems(f"{jpg}/{v}")):
        t = f"{d}/{i:06d}.jpg"
        if not os.path.lexists(t):
            os.symlink(f"{jpg}/{v}/{s}.jpg", t)
    return d


def merge(per_obj, h, w):
    """Same merge rule as tools/vos_inference.put_per_obj_mask."""
    m = np.zeros((h, w), np.uint8)
    for oid in sorted(per_obj)[::-1]:
        pm = per_obj[oid]
        if pm.shape != (h, w):  # some GT annotations are lower-res than the frames
            pm = cv2.resize(pm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        m[pm] = oid
    return m


def collect(gen, thresh=0.0):
    for fi, oids, logits in gen:
        yield fi, {o: (logits[i] > thresh).cpu().numpy().reshape(logits.shape[-2:]) for i, o in enumerate(oids)}


@torch.inference_mode()
@torch.autocast(device_type="cuda", dtype=torch.bfloat16)
def run(predictor, vdir, gt0, mode, n):
    """Returns {frame: {obj_id: bool mask}}, reset info."""
    st = predictor.init_state(video_path=vdir, offload_video_to_cpu=True, offload_state_to_cpu=True,
                              async_loading_frames=False)
    objs = [int(o) for o in np.unique(gt0) if o > 0]
    for o in objs:
        predictor.add_new_mask(st, frame_idx=0, obj_id=o, mask=gt0 == o)
    preds, info = {}, {}
    if mode == "keep":
        for fi, m in collect(predictor.propagate_in_video(st)):
            preds[fi] = m
        return preds, info
    R = int(n * RESET_FRAC)  # first post-reset frame
    for fi, m in collect(predictor.propagate_in_video(st)):
        preds[fi] = m
        if fi == R - 1:
            break
    seed = {o: preds[R - 1][o] for o in objs}
    info["empty_seed_objs"] = [o for o in objs if not seed[o].any()]
    predictor.reset_state(st)  # official API: clears memory, prompts and object ids
    for o in objs:
        predictor.add_new_mask(st, frame_idx=R - 1, obj_id=o, mask=seed[o])
    for fi, m in collect(predictor.propagate_in_video(st, start_frame_idx=R - 1)):
        if fi >= R:
            preds[fi] = m
    return preds, info


def score(preds, ann, names, objs, h, w):
    """rows[(frame, obj)] = (J, F) via official Evaluator, one frame at a time."""
    out = {}
    for f in range(1, len(names)):
        gt = load_gt(f"{ann}/{names[f]}.png")
        pm = merge(preds[f], h, w)
        ev = Evaluator()
        ev.feed_frame(mask=pm, gt=gt)
        for o in objs:
            j = ev.object_iou[o][0] if o in ev.object_iou else 1.0
            b = ev.boundary_f[o][0] if o in ev.boundary_f else 1.0
            out[(f, o)] = (j * 100, b * 100)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--per-dataset", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: total videos")
    ap.add_argument("--max-frames", type=int, default=MAX_FRAMES)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pf_path, vid_path = f"{a.out}/per_frame.csv", f"{a.out}/videos.csv"
    done = set()
    if os.path.exists(vid_path):
        done = {(r["dataset"], r["video"]) for r in csv.DictReader(open(vid_path))}
    plan = []
    for name in a.datasets:
        vids, pool = select_videos(name, a.per_dataset, a.max_frames)
        print(f"{name}: {len(vids)} of {pool} eligible -> {vids}", flush=True)
        plan += [(name, v) for v in vids]
    if a.limit:
        plan = plan[: a.limit]
    predictor = build_sam2_video_predictor(CFG, CKPT, device="cuda")
    new_pf, new_v = not os.path.exists(pf_path), not os.path.exists(vid_path)
    with open(pf_path, "a", newline="") as fpf, open(vid_path, "a", newline="") as fv:
        wpf = csv.writer(fpf)
        wv = csv.writer(fv)
        if new_pf:
            wpf.writerow(["dataset", "video", "obj_id", "condition", "frame", "rel_frame", "J", "F", "JF", "seed_empty"])
        if new_v:
            wv.writerow(["dataset", "video", "num_frames", "reset_frame", "num_objs", "empty_seed_objs",
                         "pre_reset_identical", "sec_keep", "sec_clear"])
        for name, v in plan:
            if (name, v) in done:
                continue
            try:
                _, ann = DATASETS[name]
                vdir = stage(name, v, a.stage)
                names = stems(f"{DATASETS[name][0]}/{v}")
                n = len(names)
                gt0 = load_gt(f"{ann}/{v}/{names[0]}.png")
                h, w = gt0.shape
                objs = [int(o) for o in np.unique(gt0) if o > 0]
                R = int(n * RESET_FRAC)
                t0 = time.time()
                keep, _ = run(predictor, vdir, gt0, "keep", n)
                t1 = time.time()
                clear, info = run(predictor, vdir, gt0, "clear", n)
                t2 = time.time()
                ident = all(np.array_equal(keep[f][o], clear[f][o]) for f in range(R) for o in objs)
                ann_v = f"{ann}/{v}"
                rows = []  # written only after both conditions succeed (no partial videos)
                for cond, preds in (("keep", keep), ("clear", clear)):
                    sc = score(preds, ann_v, names, objs, h, w)
                    for (f, o), (j, b) in sorted(sc.items()):
                        rows.append([name, v, o, cond, f, f - R, f"{j:.4f}", f"{b:.4f}", f"{(j + b) / 2:.4f}",
                                     int(o in info["empty_seed_objs"])])
                wpf.writerows(rows)
                wv.writerow([name, v, n, R, len(objs), len(info["empty_seed_objs"]), int(ident),
                             f"{t1 - t0:.1f}", f"{t2 - t1:.1f}"])
                fpf.flush()
                fv.flush()
                print(f"[{name}/{v}] frames={n} reset@{R} objs={len(objs)} pre_reset_identical={ident} "
                      f"empty_seeds={info['empty_seed_objs']} keep={t1 - t0:.0f}s clear={t2 - t1:.0f}s", flush=True)
            except Exception as e:  # skip this video, keep going; reported in FAILED lines
                print(f"FAILED [{name}/{v}] {type(e).__name__}: {str(e)[:200]}", flush=True)
            keep = clear = None
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
