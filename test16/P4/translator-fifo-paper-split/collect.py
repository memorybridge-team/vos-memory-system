"""Generate synchronized half-precision Small→Base rows from independent Cutie rollouts."""
import argparse
import hashlib
import heapq
import json
import time
from pathlib import Path

import numpy as np
import torch
from run import InferenceCore, mask, rgb

from build_manifest import HERE, digest, frame_paths
from legacy_models import nets
from translator import WIDTH

TOKENS_PER_WRITE = 128


def work_order(rows, workers):
    """Balance frame counts across devices while keeping a video on one device."""
    heap = [(0, i) for i in range(workers)]
    bins = [[] for _ in heap]
    for row in sorted(rows, key=lambda r: (-(r["last"]-r["first"]+1), r["video"])):
        count, worker = heapq.heappop(heap)
        bins[worker].append(row)
        heapq.heappush(heap, (count + row["last"] - row["first"] + 1, worker))
    # Spread datasets through the run so smoke and progress cover both.
    for part in bins:
        part.sort(key=lambda r: hashlib.sha256(f"7:{r['dataset']}:{r['video']}".encode()).digest())
    return bins


def configure():
    assert torch.cuda.device_count() == 1
    torch.manual_seed(7)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def cache_path(root, row):
    return root / row["dataset"] / row["role"] / f"{row['video']}.pt"


@torch.inference_mode()
def collect(row, networks):
    paths = frame_paths(Path(row["rgb"]), "jpg")
    ann = Path(row["ann"])
    assert len(paths) == row["n"]
    starts = {int(i): ids for i, ids in row["prompts"].items()}
    stops = {int(obj): end for obj, end in row["stops"].items()}
    cores = [InferenceCore(net, cfg) for net, cfg in networks]
    seed = int(hashlib.sha256(f"7:{row['dataset']}:{row['video']}".encode()).hexdigest()[:12], 16)
    generator = torch.Generator().manual_seed(seed)
    pairs = [[], []]
    coords = []
    first = row["first"]
    for i in range(first, row["last"] + 1):
        path = paths[i]
        frame = rgb(path)
        ids = starts.get(i)
        prompt = None
        if ids:
            labels = mask(ann / (path.stem + ".png"), False)
            present = np.isin(labels, ids)
            assert set(np.unique(labels[present])) == set(ids)
            prompt = torch.from_numpy(np.where(present, labels, 0).astype(np.int64)).cuda()
        for core in cores:
            core.step(frame, prompt, ids)
        assert cores[0].curr_ti == cores[1].curr_ti == i - first
        assert cores[0].last_mem_ti == cores[1].last_mem_ti
        if cores[0].last_mem_ti != i - first:
            continue
        a, b = (core.memory.work_mem for core in cores)
        grid = cores[0].memory.HW
        assert grid == cores[1].memory.HW and a.buckets == b.buckets
        for bucket, objects in a.buckets.items():
            assert a.k[bucket].shape == b.k[bucket].shape
            for obj in objects:
                if i > stops[obj]:
                    continue
                positions = torch.randperm(grid, generator=generator)[:TOKENS_PER_WRITE]
                idx = positions.cuda()
                for out, bank in zip(pairs, (a, b)):
                    rows = torch.cat((bank.k[bucket][..., -grid:], bank.s[bucket][..., -grid:].log(),
                                      bank.v[obj][..., -grid:]), dim=1)[0, :, idx].T
                    out.append(rows.half())
                coords.append(torch.column_stack((torch.full_like(positions, int(path.stem)),
                                                  torch.full_like(positions, obj), positions)))
    x, y = (torch.cat(parts).cpu() for parts in pairs)
    pos = torch.cat(coords).to(torch.int32)
    assert x.shape == y.shape == (len(pos), WIDTH) and len(pos) > 0
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    return x, y, pos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    configure()
    manifest = HERE / "manifest.json"
    rows = json.loads(manifest.read_text())["videos"]
    if args.smoke:
        groups = {}
        for row in sorted(rows, key=lambda r: (len(r["stops"]) == 1, r["last"]-r["first"])):
            groups.setdefault((row["dataset"], row["role"]), row)
        rows = list(groups.values())
    todo = work_order(rows, args.workers)[args.worker]
    root = HERE / ("smoke_pairs" if args.smoke else "pairs")
    fingerprint = hashlib.sha256((digest(manifest) + digest(HERE / "collect.py")).encode()).hexdigest()
    networks = nets()
    for net, cfg in networks:
        net.requires_grad_(False)
        cfg.max_internal_size = 480
    for number, row in enumerate(todo, 1):
        out = cache_path(root, row)
        if out.exists():
            store = torch.load(out, mmap=True, map_location="cpu", weights_only=True)
            assert store["fingerprint"] == fingerprint
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        x, y, pos = collect(row, networks)
        tmp = out.with_suffix(".tmp")
        torch.save(dict(x=x, y=y, position=pos, fingerprint=fingerprint), tmp)
        tmp.replace(out)
        frames = row["last"] - row["first"] + 1
        print(json.dumps(dict(worker=args.worker, done=number, total=len(todo), dataset=row["dataset"],
                              role=row["role"], video=row["video"], frames=frames, rows=len(x),
                              seconds=round(time.monotonic()-t0,3))), flush=True)


if __name__ == "__main__":
    main()
