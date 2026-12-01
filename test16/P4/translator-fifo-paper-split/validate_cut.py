"""Compare frozen checkpoints on a small, predetermined development-video cohort."""
import argparse
import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from pipeline import predict
from run import mask, score_frame

from build_manifest import HERE, digest, frame_paths, mask_ids, write_json
from fit import load_old
from legacy_models import nets
from translator import MemoryTranslator

N_PER_DATASET = 4
METHODS = {"small": "small", "base": "base", "direct": "direct",
           "davis_v1": "translator", "paper_split": "translator"}


def plan():
    rows = json.loads((HERE / "manifest.json").read_text())["videos"]
    ranked = sorted((r for r in rows if r["role"] == "validation"),
                    key=lambda r: hashlib.sha256(f"cutie-paper-dev:{r['video']}".encode()).digest())
    counts = defaultdict(int)
    selections = []
    for row in ranked:
        ds = row["dataset"]
        if counts[ds] == N_PER_DATASET:
            continue
        rgbs = frame_paths(Path(row["rgb"]), "jpg")
        anns = Path(row["ann"])
        ids = sorted(mask_ids(anns / (rgbs[0].stem + ".png")))
        if not ids or set(ids) != set(map(int, row["stops"])):
            continue
        if ds == "LVOSv2":
            meta = Path(row["rgb"]).parent.parent / "val_meta.json"
            objects = json.loads(meta.read_text())["videos"][row["video"]]["objects"]
            if set(map(int, objects)) != set(ids) or any(
                int(obj["frame_range"]["start"]) != int(rgbs[0].stem)
                or int(obj["frame_range"]["end"]) != int(rgbs[-1].stem)
                for obj in objects.values()
            ):
                continue
        if {p.stem for p in rgbs} != {p.stem for p in anns.glob("*.png")} or len(rgbs) < 8:
            continue
        counts[ds] += 1
        selections.append(dict(dataset=ds, video=row["video"], ids=ids,
                               n=len(rgbs), cut=len(rgbs)//2, rgb=row["rgb"], ann=row["ann"]))
    assert dict(counts) == {"MOSEv2": N_PER_DATASET, "LVOSv2": N_PER_DATASET}
    write_json(HERE / "cut_plan.json", selections)


@torch.inference_mode()
def evaluate(worker, checkpoint_dir, methods):
    import cv2
    cv2.setNumThreads(1)
    assert torch.cuda.device_count() == 1
    torch.manual_seed(7)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    models = {"davis_v1": load_old(device)}
    models["paper_split"] = MemoryTranslator().cuda().eval()
    checkpoint = checkpoint_dir / "best.pt"
    chosen = torch.load(checkpoint, map_location=device, weights_only=True)
    models["paper_split"].load_state_dict(chosen["model"])
    check = json.loads((checkpoint_dir / "validation.json").read_text())["checkpoint_sha256"]
    assert digest(checkpoint) == check
    networks = nets()
    for _, cfg in networks:
        cfg.max_internal_size = 480
    cut_plan = HERE / "cut_plan.json"
    folder = checkpoint_dir / "validation_rollouts"
    folder.mkdir(exist_ok=True)
    for row in json.loads(cut_plan.read_text())[worker::2]:
        paths = frame_paths(Path(row["rgb"]), "jpg")
        ann = Path(row["ann"])
        a = mask(ann / (paths[0].stem + ".png"), False)
        a[a == 255] = 0
        prompt = torch.from_numpy(a.astype(np.int64)).cuda()
        assert len(paths) == row["n"] and sorted(int(v) for v in np.unique(a) if v) == row["ids"]
        for name in methods:
            variant = METHODS[name]
            dest = folder / f"{row['dataset']}-{row['video']}-{name}.json"
            signature = dict(checkpoint=check, plan=digest(cut_plan), method=name, **row)
            if dest.exists():
                assert json.loads(dest.read_text())["signature"] == signature
                continue
            labels = []
            cut = row["cut"]
            def capture(i, _path, output):
                if i > cut:
                    labels.append(output.to(torch.uint8).cpu().numpy())
            start = time.monotonic()
            _, reads = predict(paths, row, cut, variant, networks, models.get(name), prompt, capture)
            assert len(labels) == len(paths)-cut-1 and reads == 0
            def score(item):
                i, label = item
                return score_frame(i,paths[i],ann,row["ids"],label,False)
            with ThreadPoolExecutor(max_workers=4) as pool:
                frames = list(pool.map(score,enumerate(labels,cut+1)))
            write_json(dest, dict(signature=signature, frames=frames))
            print(row["dataset"], row["video"], name, round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", action="store_true")
    p.add_argument("--worker", type=int, choices=(0,1))
    p.add_argument("--checkpoint-dir", type=Path, default=HERE)
    p.add_argument("--method", choices=METHODS, action="append")
    args = p.parse_args()
    if args.plan:
        plan()
    else:
        assert args.worker is not None
        evaluate(args.worker, args.checkpoint_dir, args.method or METHODS)
