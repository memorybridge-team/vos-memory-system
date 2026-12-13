#!/usr/bin/env python3
"""Per-case effect of the contrast gain (x_vm - x) in the four gain runs: where the mean change comes from.

Usage: python experiments/gain_case_breakdown.py <case root>
<case root> holds large_pumavos{,_gain}, large_m3vos{,_gain}, base_pumavos{,_gain}, base_m3vos{,_gain}
(gpu-server: vos/runs/unseen; local copy: runs/closed-form-slb-20261108/vos). Needs numpy.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_linear_vos import join, load  # noqa: E402

root = Path(sys.argv[1])
for tag, extra in [("large_pumavos_gain", "large_pumavos"), ("large_m3vos_gain", "large_m3vos"),
                   ("base_pumavos_gain", "base_pumavos"), ("base_m3vos_gain", "base_m3vos")]:
    cases, _ = join(load(root / tag), [str(root / extra)], {})
    labels = ("50",) if "m3vos" in tag else ("25", "50", "75")
    keys = sorted(k for k in cases if k[2] in labels and all(m in cases[k] for m in ("conv", "conv_vm", "base")))
    print(f"== {tag}: {len(keys)} cases")
    for a in ("affine", "conv", "conv_split"):
        d = np.array([cases[k][a + "_vm"] - cases[k][a] for k in keys]) * 100
        up, down = d > 20, d < -20
        before = np.array([cases[k][a] - cases[k]["base"] for k in keys]) * 100 < -20
        after = np.array([cases[k][a + "_vm"] - cases[k]["base"] for k in keys]) * 100 < -20
        print(f"  {a:10s} mean {d.mean():+.2f} median {np.median(d):+.2f} | >+20: {up.sum()} <-20: {down.sum()} "
              f"| mean of the rest {d[~(up | down)].mean():+.2f} | below target by 20: {before.sum()} -> {after.sum()} "
              f"(rescued {(before & ~after).sum()}, new {(~before & after).sum()})")
    d = np.array([cases[k]["conv_vm"] - cases[k]["conv"] for k in keys]) * 100
    order = np.argsort(d)
    print("  conv cases below -20:", [(keys[i][0], keys[i][1], keys[i][2], round(float(d[i]), 1)) for i in order if d[i] < -20])
    print("  conv cases above +20:", [(keys[i][0], keys[i][1], keys[i][2], round(float(d[i]), 1)) for i in order[::-1] if d[i] > 20])
