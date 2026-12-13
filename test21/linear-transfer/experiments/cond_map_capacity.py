#!/usr/bin/env python3
"""Capacity check for the conditioning record, Small -> Large (state level, closed form).

The J&F diagnostic put the Large loss in the translated conditioning record's spatial memory, and
every case is restored to about the same R^2 (cond_record_analysis.py). This asks how far a
closed-form map with more input can raise that record's R^2 above conv3_mean:
  affine_mean     1x1 + spatial mean                         (128 inputs)
  conv3_mean      3x3 + spatial mean, the map used for J&F    (640)
  conv5_mean      5x5 + spatial mean                          (1,664)
  conv3_mean_ptr  conv3_mean + Small's conditioning pointer   (896)
  conv5_mean_ptr  conv5_mean + Small's conditioning pointer   (1,920)
Only conditioning records are used. Fit on a hash-ordered subset of the fit split; alpha chosen on
LVOS validation (development MSE, ties to the smaller alpha); FP64 raw sums on the GPU; R^2 is the
variance-weighted R^2 of linear_transfer.regression.metrics (each split's own mean), as results.json.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
from large_closed_form import catalog_splits  # noqa: E402
from linear_transfer.regression import Moments, metrics, select_alpha, solve  # noqa: E402

OFFSETS5 = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)]
INNER = [i for i, (dy, dx) in enumerate(OFFSETS5) if abs(dy) <= 1 and abs(dx) <= 1]
CENTER = OFFSETS5.index((0, 0))
MEAN, POINTER, BIAS = list(range(1600, 1664)), list(range(1664, 1920)), 1920


def cols(offsets):
    return [i * 64 + c for i in offsets for c in range(64)]


CANDIDATES = {
    "affine_mean": cols([CENTER]) + MEAN,
    "conv3_mean": cols(INNER) + MEAN,
    "conv5_mean": cols(range(25)) + MEAN,
    "conv3_mean_ptr": cols(INNER) + MEAN + POINTER,
    "conv5_mean_ptr": cols(range(25)) + MEAN + POINTER,
}
ALPHAS = [0.0, 1e-8, 1e-6, 1e-4, 1e-2]
EVAL = ("development", "pumavos", "m3vos", "vost")


class CondRecords(torch.utils.data.Dataset):
    def __init__(self, items, root):
        self.items, self.root = items, Path(root)

    def __len__(self):
        return len(self.items)

    def load(self, relative):
        path = self.root / relative
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != Path(str(path) + ".sha256").read_text().split()[0]:
            raise ValueError(f"sha256 mismatch: {path}")
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)["canonical_state"]

    def __getitem__(self, index):
        split, row = self.items[index]
        s, t = self.load(row["small"]), self.load(row["large"])
        if not torch.equal(s.is_conditioning, t.is_conditioning) or not torch.equal(s.validity, t.validity):
            raise ValueError(f"record layout differs: {row['relative']}")
        keep = s.validity[0, 0] & s.is_conditioning[0, 0]
        return split, s.spatial_memory[0, 0][keep], s.object_pointer[0, 0][keep], t.spatial_memory[0, 0][keep]


def design(x, p):
    """x [64,64,64] one record, p [256] -> [4096, 1921]: 5x5 (dy,dx,channel), mean, pointer, 1."""
    h, w = x.shape[1:]
    pad = F.pad(x[None], (2, 2, 2, 2))[0]
    parts = [pad[:, 2 + dy:2 + dy + h, 2 + dx:2 + dx + w].reshape(64, -1).T for dy, dx in OFFSETS5]
    n = h * w
    parts += [x.mean((1, 2)).expand(n, 64), p.expand(n, 256), torch.ones(n, 1, dtype=x.dtype, device=x.device)]
    return torch.cat(parts, 1)


def moments(sums, idx):
    n = int(round(float(sums["xx"][BIAS, BIAS])))
    sx, sy = sums["xx"][BIAS, idx], sums["xy"][BIAS]
    m = Moments(len(idx), 64)
    m.n, m.mx, m.my = n, sx / n, sy / n
    m.xx = sums["xx"][idx][:, idx] - n * torch.outer(m.mx, m.mx)
    m.xy = sums["xy"][idx] - n * torch.outer(m.mx, m.my)
    m.yy = sums["y2"] - n * m.my.square()
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default="/workspace/states/indexes/catalog.json")
    parser.add_argument("--root", default="/workspace/states")
    parser.add_argument("--fit-cases", type=int, default=6000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    splits = catalog_splits(args.catalog)
    fit = sorted(splits["fit"], key=lambda r: hashlib.sha256(r["relative"].encode()).hexdigest())[:args.fit_cases]
    items = [("fit", r) for r in fit] + [(name, r) for name in EVAL for r in splits[name]]
    device = torch.device("cuda")
    sums = {name: dict(xx=torch.zeros(1921, 1921, dtype=torch.float64, device=device),
                       xy=torch.zeros(1921, 64, dtype=torch.float64, device=device),
                       y2=torch.zeros(64, dtype=torch.float64, device=device)) for name in ("fit",) + EVAL}
    loader = torch.utils.data.DataLoader(CondRecords(items, args.root), batch_size=None, num_workers=args.workers)
    started, records = time.time(), {name: 0 for name in sums}
    for step, (split, xs, ps, ys) in enumerate(loader):
        for x, p, y in zip(xs, ps, ys):
            a = design(x.to(device).double(), p.to(device).double())
            yy = y.to(device).double().reshape(64, -1).T
            sums[split]["xx"] += a.T @ a
            sums[split]["xy"] += a.T @ yy
            sums[split]["y2"] += yy.square().sum(0)
            records[split] += 1
        if step % 1000 == 0:
            print(f"{step}/{len(items)} {time.time() - started:.0f}s", flush=True)
    sums = {k: {n: v.cpu() for n, v in s.items()} for k, s in sums.items()}
    report = dict(fit_cases=len(fit), records=records, seconds=time.time() - started, alphas=ALPHAS, candidates={})
    for name, idx in CANDIDATES.items():
        stats = {split: moments(sums[split], idx) for split in sums}
        fit_rms2 = stats["fit"].rms2()
        rows = []
        for alpha in ALPHAS:
            model = solve(stats["fit"], alpha)
            row = dict(alpha=alpha, development_mse=metrics(stats["development"], model, fit_rms2)["mse"], model=model)
            rows.append(row)
        chosen = select_alpha(rows)
        report["candidates"][name] = dict(inputs=len(idx), alpha=chosen["alpha"],
                                          development_mse={str(r["alpha"]): r["development_mse"] for r in rows},
                                          r2={split: metrics(stats[split], chosen["model"], fit_rms2)["r2_variance_weighted"]
                                              for split in ("fit",) + EVAL})
        print(name, len(idx), "alpha", chosen["alpha"], {k: round(v, 4) for k, v in report["candidates"][name]["r2"].items()}, flush=True)
    Path(args.output).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
