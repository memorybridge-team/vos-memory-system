"""Collect paired sensory vectors at two positions per training object."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from build_manifest import HERE, digest, frame_paths
from collect import configure, work_order
from legacy_models import ROOT, nets
from run import InferenceCore, mask, rgb
from validate_all_baselines import WEIGHT_HASHES

MANIFEST_SHA = "824eae29279b802a2d4674d99923c1ccfabeb68b0f4e43067be0cdfbe235a4a5"
SITES = 256


def training_rows():
    path = HERE / "manifest.json"
    assert digest(path) == MANIFEST_SHA
    rows = [r for r in json.loads(path.read_text())["videos"] if r["role"] == "train"]
    assert len(rows) == 3383 and len({(r["dataset"],r["video"]) for r in rows}) == len(rows)
    return rows


def fingerprint():
    return digest(Path(__file__)) + ":" + MANIFEST_SHA


@torch.inference_mode()
def collect(row, networks):
    paths = frame_paths(Path(row["rgb"]), "jpg")
    ann = Path(row["ann"])
    assert len(paths) == row["n"]
    starts = {int(i):objs for i,objs in row["prompts"].items()}
    capture = defaultdict(list)
    for i, objects in starts.items():
        for obj in objects:
            end = row["stops"][str(obj)]
            for t in sorted({(i+end+1)//2, end}):
                capture[t].append(obj)
    cores = [InferenceCore(net, cfg) for net,cfg in networks]
    seed = int(hashlib.sha256(f"7:{row['dataset']}:{row['video']}".encode()).hexdigest()[:15],16)
    generator = torch.Generator().manual_seed(seed)
    xs, ys, positions = [], [], []
    for i in range(row["first"], row["last"]+1):
        frame = rgb(paths[i])
        ids = starts.get(i)
        prompt = None
        if ids:
            gt = mask(ann / (paths[i].stem+".png"), False)
            selected = np.isin(gt, ids)
            assert set(np.unique(gt[selected])) == set(ids)
            prompt = torch.as_tensor(np.where(selected,gt,0), dtype=torch.long, device="cuda")
        for core in cores:
            core.step(frame, prompt, ids)
        for obj in capture.get(i, []):
            x, y = [core.memory.sensory[obj] for core in cores]
            assert x.shape == y.shape and x.shape[:2] == (1,256)
            idx = torch.randperm(x.shape[2]*x.shape[3], generator=generator)[:SITES]
            ix = idx.cuda()
            for tensor, output in [(x,xs),(y,ys)]:
                output.append(tensor.flatten(2)[0,:,ix].T.contiguous().half().cpu())
            positions.append(torch.stack([torch.full_like(idx,i),torch.full_like(idx,obj),idx],dim=1).int())
    x,y = torch.cat(xs),torch.cat(ys)
    loc = torch.cat(positions)
    assert len(x)==len(y)==len(loc)>0 and torch.isfinite(x).all() and torch.isfinite(y).all()
    return dict(x=x,y=y,position=loc)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=(0,1), required=True)
    args=parser.parse_args()
    configure()
    cv2.setNumThreads(1)
    for size in ("small","base"):
        assert digest(ROOT/"weights"/f"cutie-{size}-mega.pth")==WEIGHT_HASHES[size]
    networks=nets()
    for net,cfg in networks:
        net.requires_grad_(False)
        cfg.max_internal_size=480
    version=fingerprint()
    for i,row in enumerate(work_order(training_rows(),2)[args.worker],1):
        folder=OUT/"pairs"/row["dataset"]
        folder.mkdir(exist_ok=True,parents=True)
        path=folder/(row["video"]+".pt")
        signature=(version,row["dataset"],row["video"])
        if path.exists():
            assert torch.load(path,weights_only=True,mmap=True)["signature"]==signature
            continue
        data=collect(row,networks)
        temp=path.with_suffix(".tmp")
        torch.save(dict(signature=signature,**data),temp)
        temp.replace(path)
        print(i,row["dataset"],row["video"],len(data["x"]),flush=True)


if __name__=="__main__":
    main()
