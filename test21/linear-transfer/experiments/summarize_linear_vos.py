#!/usr/bin/env python3
"""Summarize live handoff J&F (unseen_eval case schema) with video-clustered paired bootstrap.

A case is (video, object, switch label). New runs may be joined with earlier design-review runs on
the same cases; 'small' and 'base' must then agree exactly (the evaluator is deterministic), which
is checked and reported. Scores are mean J&F over GT-visible post-switch frames, x100, case-equal.
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np


def load(directory):
    cases = {}
    for path in glob.glob(os.path.join(directory, "cases", "*.json")):
        r = json.loads(Path(path).read_text())
        for label, row in r["switches"].items():
            key = (r["video"], r["object"], label)
            cases[key] = {m: v["JF"] for m, v in row.items()
                          if isinstance(v, dict) and "JF" in v and not m.endswith("_first30") and v.get("JF") is not None}
            cases[key]["_n"] = row["base"]["n"]
    return cases


def join(primary, extras, rename):
    """Add methods of earlier runs on identical cases; native rows must match."""
    merged, mismatches = {k: dict(v) for k, v in primary.items()}, []
    for directory in extras:
        tag = Path(directory).name
        for key, row in load(directory).items():
            if key not in merged:
                continue
            for native in ("small", "base"):
                if native in row and abs(row[native] - merged[key][native]) > 1e-9:
                    mismatches.append(dict(tag=tag, case=list(key), method=native, delta=row[native] - merged[key][native]))
            for method, value in row.items():
                name = rename.get(f"{tag}:{method}", method)
                if method in ("small", "base", "_n", "target_ref") or name in merged[key]:
                    continue
                merged[key][name] = value
    return merged, mismatches


def clustered(diffs, videos, rng, draws=5000):
    unique = sorted(set(videos))
    index = {v: i for i, v in enumerate(unique)}
    sums = np.zeros(len(unique))
    counts = np.zeros(len(unique))
    for d, v in zip(diffs, videos):
        sums[index[v]] += d
        counts[index[v]] += 1
    picks = rng.integers(0, len(unique), size=(draws, len(unique)))
    means = sums[picks].sum(1) / counts[picks].sum(1)
    return [float(np.quantile(means, .025)), float(np.quantile(means, .975))]


def table(cases, methods, labels, references):
    rng = np.random.default_rng(7)
    out = {}
    for label in labels + (["all"] if len(labels) > 1 else []):
        keys = sorted(k for k in cases if label == "all" or k[2] == label)
        keys = [k for k in keys if all(m in cases[k] for m in methods)]
        if not keys:
            continue
        videos = [k[0] for k in keys]
        row = dict(cases=len(keys), videos=len(set(videos)), methods={})
        for m in methods:
            values = np.array([cases[k][m] for k in keys]) * 100
            row["methods"][m] = dict(JF=float(values.mean()))
            for ref in references:
                if ref == m or ref not in methods:
                    continue
                diffs = values - np.array([cases[k][ref] for k in keys]) * 100
                row["methods"][m][f"vs_{ref}"] = dict(mean=float(diffs.mean()), ci95=clustered(diffs, videos, rng),
                                                      median=float(np.median(diffs)), within2=float(np.mean(np.abs(diffs) <= 2)),
                                                      below20=float(np.mean(diffs < -20)),
                                                      wins=int((diffs > 0).sum()), losses=int((diffs < 0).sum()))
        out[label] = row
    return out


def markdown(result, methods, references):
    lines = []
    for label, row in result.items():
        title = "switch 25/50/75 average" if label == "all" else f"switch {label}%"
        lines += [f"### {title}: {row['cases']} cases, {row['videos']} videos", "",
                  "| method | J&F | " + " | ".join(f"Δ vs {r} [95% CI]" for r in references) + " |",
                  "|---|---:|" + "---:|" * len(references)]
        for m in methods:
            item = row["methods"][m]
            cells = []
            for r in references:
                v = item.get(f"vs_{r}")
                cells.append("" if v is None else f"{v['mean']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]")
            lines.append(f"| {m} | {item['JF']:.2f} | " + " | ".join(cells) + " |")
        ref = references[0]
        lines += ["", f"Per-case Δ vs {ref}: median / share within ±2 / share below -20", ""]
        for m in methods:
            v = row["methods"][m].get(f"vs_{ref}")
            if v is not None:
                lines.append(f"- {m}: {v['median']:+.2f} / {100 * v['within2']:.0f}% / {100 * v['below20']:.0f}%")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="case directory of the new run")
    parser.add_argument("--join", action="append", default=[], help="earlier case directories on the same cases")
    parser.add_argument("--rename", action="append", default=[], help="tag:method=new_name for joined methods")
    parser.add_argument("--methods", required=True)
    parser.add_argument("--references", default="base,small")
    parser.add_argument("--labels", default="25,50,75")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rename = dict(item.split("=") for item in args.rename)
    cases, mismatches = join(load(args.run), args.join, rename)
    methods, references = args.methods.split(","), args.references.split(",")
    result = table(cases, methods, args.labels.split(","), references)
    payload = dict(run=args.run, joined=args.join, native_mismatches=mismatches, total_cases=len(cases), result=result,
                   missing={m: sum(1 for c in cases.values() if m not in c) for m in methods})
    Path(args.output).write_text(json.dumps(payload, indent=1))
    Path(args.output).with_suffix(".md").write_text(markdown(result, methods, references))
    print(markdown(result, methods, references))
    print("native mismatches:", len(mismatches), "missing:", payload["missing"])


if __name__ == "__main__":
    main()
