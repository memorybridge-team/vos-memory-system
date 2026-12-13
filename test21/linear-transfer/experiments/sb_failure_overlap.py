#!/usr/bin/env python3
"""Do linear and non-linear translators fail on the same cases?

Cases are (video, object, switch) of summarize_linear_vos.py (live J&F x100, same cases, joined runs).
For a linear method L and a non-linear method N, with d_X = J&F(X) - J&F(base) per case:
  * Spearman rank correlation of d_L and d_N over cases, with a video-clustered bootstrap CI
    (5000 draws, seed 7: videos resampled with replacement, all their cases kept);
  * collapse overlap: cases with d < -20 for L only, N only, both;
  * where the mean gap d_N - d_L comes from: collapsed cases (collapsed by either) versus the rest.

Usage (needs numpy; gpu-server env28):
  python experiments/sb_failure_overlap.py --run RUN [--join DIR ...] --linear conv,conv_vm --nonlinear tf,e2e3_ctx_f \\
      --labels 25,50,75 --output out.json
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_linear_vos import join, load  # noqa: E402

COLLAPSE = -20.


def ranks(a):
    order = np.argsort(a, kind="mergesort")
    out = np.empty(len(a))
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        out[order[i:j + 1]] = (i + j) / 2
        i = j + 1
    return out


def spearman(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def clustered_spearman(x, y, videos, draws=5000, seed=7):
    unique = sorted(set(videos))
    index = {v: [i for i, w in enumerate(videos) if w == v] for v in unique}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        picks = rng.integers(0, len(unique), len(unique))
        ids = np.concatenate([index[unique[p]] for p in picks])
        out.append(spearman(x[ids], y[ids]))
    out = np.array(out)
    return [float(np.nanquantile(out, .025)), float(np.nanquantile(out, .975))]


def compare(cases, keys, base, lin, non):
    videos = [k[0] for k in keys]
    d_l = np.array([cases[k][lin] - cases[k][base] for k in keys]) * 100
    d_n = np.array([cases[k][non] - cases[k][base] for k in keys]) * 100
    cl, cn = d_l < COLLAPSE, d_n < COLLAPSE
    either = cl | cn
    gap = d_n - d_l
    return dict(
        cases=len(keys), videos=len(set(videos)), mean_gain_linear=float(d_l.mean()), mean_gain_nonlinear=float(d_n.mean()),
        mean_gap=float(gap.mean()), median_gap=float(np.median(gap)),
        spearman=spearman(d_l, d_n), spearman_ci95=clustered_spearman(d_l, d_n, videos),
        collapse_linear=int(cl.sum()), collapse_nonlinear=int(cn.sum()), collapse_both=int((cl & cn).sum()),
        collapse_linear_only=int((cl & ~cn).sum()), collapse_nonlinear_only=int((cn & ~cl).sum()),
        gap_from_collapsed_cases=float(gap[either].sum() / len(keys)), gap_from_other_cases=float(gap[~either].sum() / len(keys)),
        share_within_2=float(np.mean(np.abs(gap) <= 2)), nonlinear_better_by_5=int((gap > 5).sum()), linear_better_by_5=int((gap < -5).sum()))


def markdown(result):
    lines = ["| linear | non-linear | cases | Spearman [95% CI] | collapsed L / N / both | gap N-L (mean) | from collapsed / other cases |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in result:
        c = row["stats"]
        lines.append(f"| {row['linear']} | {row['nonlinear']} | {c['cases']} | {c['spearman']:.2f} [{c['spearman_ci95'][0]:.2f}, {c['spearman_ci95'][1]:.2f}] "
                     f"| {c['collapse_linear']} / {c['collapse_nonlinear']} / {c['collapse_both']} | {c['mean_gap']:+.2f} "
                     f"| {c['gap_from_collapsed_cases']:+.2f} / {c['gap_from_other_cases']:+.2f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--join", action="append", default=[])
    parser.add_argument("--linear", required=True)
    parser.add_argument("--nonlinear", required=True)
    parser.add_argument("--labels", default="25,50,75")
    parser.add_argument("--base", default="base")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cases, mismatches = join(load(args.run), args.join, {})
    labels = tuple(args.labels.split(","))
    methods = args.linear.split(",") + args.nonlinear.split(",")
    keys = sorted(k for k in cases if k[2] in labels and all(m in cases[k] for m in methods + [args.base]))
    result = [dict(linear=lin, nonlinear=non, stats=compare(cases, keys, args.base, lin, non))
              for lin in args.linear.split(",") for non in args.nonlinear.split(",")]
    Path(args.output).write_text(json.dumps(dict(run=args.run, joined=args.join, labels=labels, native_mismatches=len(mismatches),
                                                 cases=len(keys), result=result), indent=1))
    Path(args.output).with_suffix(".md").write_text(markdown(result))
    print(markdown(result))


if __name__ == "__main__":
    main()
