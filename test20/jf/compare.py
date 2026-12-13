#!/usr/bin/env python3
"""Gemini (test20) vs the earlier six-direction run, paired by case (identical rollouts).

Mean J&F (x100) over cases per cohort/direction/switch, plus gemini-minus-X with a
video-clustered bootstrap 95% CI. Usage: python3 compare.py [--json out.json]
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

NEW = Path(__file__).resolve().parent / 'runs/unseen'
OLD = Path.home() / 'cmmt-six-direction-training/six-direction-jf-full.vzL8SW/runs/unseen'
DIRS = ['tiny-to-small', 'tiny-to-base_plus', 'tiny-to-large', 'small-to-base_plus', 'small-to-large', 'base_plus-to-large']
EXPECT = {'paper-puma': 26, 'full-m3': 530}
OTHERS = [('transformer', 'tf'), ('original_last_visible', 'olv'), ('base', 'target'), ('small', 'source')]


def boot(rows, key, n=2000, seed=0):
    vids = defaultdict(list)
    for r in rows:
        vids[r['video']].append(r['gemini'] - r[key])
    names = list(vids)
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        s = [x for v in (rnd.choice(names) for _ in names) for x in vids[v]]
        out.append(sum(s) / len(s))
    out.sort()
    return out[int(.025 * n)], out[int(.975 * n)]


result = {}
for cohort, expect in EXPECT.items():
    for d in DIRS:
        folder = NEW / cohort / d / 'cases'
        files = sorted(folder.glob('*.json')) if folder.is_dir() else []
        if not files:
            continue
        by = defaultdict(list)
        for f in files:
            a = json.load(open(f))
            b = json.load(open(OLD / cohort / d / 'cases' / f.name))
            for sw, ra in a['switches'].items():
                rb = b['switches'][sw]
                if ra['small']['JF'] is None or ra['gemini']['JF'] is None:
                    continue
                if abs(ra['small']['JF'] - rb['small']['JF']) > 1e-9 or abs(ra['base']['JF'] - rb['base']['JF']) > 1e-9:
                    raise SystemExit(f'rollout mismatch {cohort} {d} {f.name}')
                row = dict(video=a['video'], gemini=100 * ra['gemini']['JF'])
                for k, short in OTHERS:
                    row[short] = 100 * rb[k]['JF']
                by[sw].append(row)
        for sw, rows in sorted(by.items(), key=lambda kv: int(kv[0])):
            m = {k: sum(r[k] for r in rows) / len(rows) for k in ['gemini'] + [s for _, s in OTHERS]}
            diff = {s: dict(mean=m['gemini'] - m[s], ci95=boot(rows, s)) for s in ('tf', 'olv', 'target')}
            entry = dict(cases=len(rows), files=len(files), complete=len(files) == expect, mean=m, diff=diff)
            result[f'{cohort}/{d}/{sw}'] = entry
            star = '' if entry['complete'] else '*'
            diffs = ' '.join(f"-{s} {v['mean']:+5.2f}[{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]" for s, v in diff.items())
            print(f"{cohort:10s} {d:19s} sw{sw:>2s} n={len(rows):3d}{star:1s} gemini {m['gemini']:5.1f} | "
                  f"tf {m['tf']:5.1f} olv {m['olv']:5.1f} tgt {m['target']:5.1f} src {m['source']:5.1f} | {diffs}")
if '--json' in sys.argv:
    Path(sys.argv[sys.argv.index('--json') + 1]).write_text(json.dumps(result, indent=1))
