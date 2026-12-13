#!/usr/bin/env python3
"""Markdown tables from large_closed_form.py results.json (state reconstruction only)."""
import argparse
import json
from pathlib import Path

SPLITS = ["development", "mose_validation", "m3vos", "pumavos", "vost"]
LABELS = dict(development="LVOS val (dev)", mose_validation="MOSE val", m3vos="M3-VOS", pumavos="PUMaVOS", vost="VOST")


def fmt(x, digits=3):
    return "NA" if x is None else f"{x:.{digits}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    data = json.loads(Path(args.results).read_text())
    splits = [s for s in SPLITS if s in data["splits"]]
    lines = ["## 데이터", "", "| split | cases | videos | records (cond/rest) | no-object pointer records S / B / L (cond) | (rest) |",
             "|---|---:|---:|---:|---|---|"]
    for name in ["fit"] + splits:
        s = data["splits"][name]
        r, z = s["records"], s.get("no_object_records") or {}
        cond = " / ".join(str(z.get("cond", {}).get(m, "NA")) for m in "SBL")
        rest = " / ".join(str(z.get("rest", {}).get(m, "NA")) for m in "SBL")
        lines.append(f"| {LABELS.get(name, name)} | {s['cases']:,} | {s['videos']:,} | {r['cond']:,} / {r['rest']:,} | {cond} | {rest} |")
    for component in ("spatial", "pointer"):
        lines += ["", f"## {component} R² (pooled, 각 split 평균 기준)", "",
                  "| pair | map | grouping | alpha (shared or cond/rest) | " + " | ".join(LABELS[s] for s in splits) + " |",
                  "|---|---|---|---|" + "---:|" * len(splits)]
        for entry in data["results"]:
            if entry["component"] != component:
                continue
            if entry["candidate"] == "affine":
                cells = [fmt(entry["metrics"][s]["direct"]["r2"]) for s in splits]
                lines.append(f"| {entry['pair']} | direct | - | - | " + " | ".join(cells) + " |")
            for grouping in ("shared", "split"):
                alpha = (f"{entry['alpha']['shared']:g}" if grouping == "shared"
                         else f"{entry['alpha']['cond']:g} / {entry['alpha']['rest']:g}")
                cells = [fmt(entry["metrics"][s][grouping]["r2"]) for s in splits]
                lines.append(f"| {entry['pair']} | {entry['candidate']} | {grouping} | {alpha} | " + " | ".join(cells) + " |")
        lines += ["", f"### {component} R² by record group (cond / rest)", "",
                  "| pair | map | grouping | " + " | ".join(LABELS[s] for s in splits) + " |",
                  "|---|---|---|" + "---:|" * len(splits)]
        for entry in data["results"]:
            if entry["component"] != component:
                continue
            for grouping in ("shared", "split"):
                cells = [f"{fmt(entry['metrics'][s][grouping].get('r2_cond'))} / {fmt(entry['metrics'][s][grouping].get('r2_rest'))}"
                         for s in splits]
                lines.append(f"| {entry['pair']} | {entry['candidate']} | {grouping} | " + " | ".join(cells) + " |")
    Path(args.output).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
