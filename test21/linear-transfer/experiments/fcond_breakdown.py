#!/usr/bin/env python3
"""Per-case breakdown of a live fcond run (Large target): PUMaVOS 78 cases by default, or any other tag.

Reads the fcond run plus the earlier run that holds OLV, then reports:
  - wins/losses of fc_* vs conv and conv_vm, with video-clustered paired bootstrap (5,000 draws, seed 7)
  - optionally a "hard" video subset (PUMaVOS: the closed-form-slb diagnostic videos) vs the rest
  - cases that still collapse (below Large - 20) per method, and which ones fc_trunk3 fixes or creates vs conv
  - share of the Large - fc_trunk3 gap per video, and the share of the conv -> Large gap fc_trunk3 closes
Writes a JSON. Run from the run root (/workspace/linear-transfer-large-20261108):
  python experiments/fcond_breakdown.py vos/fcond_full_breakdown.json                       (PUMaVOS 78)
  python experiments/fcond_breakdown.py --tag large_m3vos_fcond --olv-from large_m3vos --hard '' --expect 110 \\
      --video-min-delta 2 vos/fcond_m3vos_breakdown.json
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

U = Path('vos/runs/unseen')
PUMAVOS_HARD = 'vlog,half_face_2,eye_area,nails,half_face_1,dog_tail,guitar'
METHODS = ['base', 'small', 'olv', 'conv', 'conv_vm', 'fc_feat3', 'fc_trunk3']

parser = argparse.ArgumentParser()
parser.add_argument('output', nargs='?', default='vos/fcond_full_breakdown.json')
parser.add_argument('--tag', default='large_pumavos_fcond')
parser.add_argument('--olv-from', default='large_pumavos', help='earlier run on the same cases that holds olv')
parser.add_argument('--hard', default=PUMAVOS_HARD, help="comma-separated hard videos; '' for none")
parser.add_argument('--expect', type=int, default=78, help='expected number of cases')
parser.add_argument('--video-min-delta', type=float, default=0.0,
                    help='print only videos whose |fc_trunk3 - conv| exceeds this')
args = parser.parse_args()
HARD = {v for v in args.hard.split(',') if v}


def load(tag):
    out = {}
    for path in glob.glob(str(U / tag / 'cases' / '*.json')):
        r = json.loads(Path(path).read_text())
        for label, row in r['switches'].items():
            key = (r['video'], int(r['object']), label)
            out[key] = {m: v['JF'] * 100 for m, v in row.items()
                        if isinstance(v, dict) and v.get('JF') is not None and not m.endswith('_first30')}
    return out


cases = load(args.tag)
prev = load(args.olv_from)
for k in cases:
    cases[k]['olv'] = prev[k]['olv']
keys = sorted(cases)
assert len(keys) == args.expect, len(keys)


def clustered(keys, a, b, draws=5000, seed=7):
    rng = np.random.default_rng(seed)
    videos = sorted({k[0] for k in keys})
    idx = {v: i for i, v in enumerate(videos)}
    sums, counts = np.zeros(len(videos)), np.zeros(len(videos))
    for k in keys:
        sums[idx[k[0]]] += cases[k][a] - cases[k][b]
        counts[idx[k[0]]] += 1
    picks = rng.integers(0, len(videos), size=(draws, len(videos)))
    means = sums[picks].sum(1) / counts[picks].sum(1)
    d = np.array([cases[k][a] - cases[k][b] for k in keys])
    return dict(mean=float(d.mean()), ci95=[float(np.quantile(means, .025)), float(np.quantile(means, .975))],
                wins=int((d > 0.05).sum()), losses=int((d < -0.05).sum()), ties=int((np.abs(d) <= 0.05).sum()),
                big_losses=int((d < -5).sum()), big_wins=int((d > 5).sum()))


def collapsed(k, m):
    return cases[k][m] < cases[k]['base'] - 20


report = {}
n = len(keys)
subsets = {f'all{n}': keys}
if HARD:
    hard = [k for k in keys if k[0] in HARD]
    rest = [k for k in keys if k[0] not in HARD]
    subsets[f'hard{len(hard)}'] = hard
    subsets[f'rest{len(rest)}'] = rest
for name, ks in subsets.items():
    row = dict(cases=len(ks), videos=len({k[0] for k in ks}),
               JF={m: float(np.mean([cases[k][m] for k in ks])) for m in METHODS})
    for a in ['fc_feat3', 'fc_trunk3', 'conv_vm']:
        for b in ['conv', 'conv_vm', 'small', 'base']:
            if a != b:
                row[f'{a}-{b}'] = clustered(ks, a, b)
    gap = row['JF']['base'] - row['JF']['conv']
    row['trunk3_closes_conv_to_large_gap'] = (row['JF']['fc_trunk3'] - row['JF']['conv']) / gap if gap else None
    row['collapsed_below_large_minus20'] = {m: [list(k) for k in ks if collapsed(k, m)] for m in METHODS[1:]}
    row['trunk3_vs_conv_collapses'] = dict(
        fixed=[list(k) for k in ks if collapsed(k, 'conv') and not collapsed(k, 'fc_trunk3')],
        new=[list(k) for k in ks if collapsed(k, 'fc_trunk3') and not collapsed(k, 'conv')])
    report[name] = row

print('subset        cases  Large  Small  OLV   conv  conv_vm fc_feat3 fc_trunk3 | trunk3-conv [CI]  W/L/T  bigL | trunk3-conv_vm [CI]')
for name, row in report.items():
    j = row['JF']
    t, v = row['fc_trunk3-conv'], row['fc_trunk3-conv_vm']
    print(f"{name:12s} {row['cases']:3d}/{row['videos']:2d} " + ' '.join(f'{j[m]:6.2f}' for m in METHODS)
          + f" | {t['mean']:+.2f} [{t['ci95'][0]:+.2f},{t['ci95'][1]:+.2f}] {t['wins']}/{t['losses']}/{t['ties']} {t['big_losses']}"
          + f" | {v['mean']:+.2f} [{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}] {v['wins']}/{v['losses']}")
    closes = row['trunk3_closes_conv_to_large_gap']
    print(f"   closes {100 * closes:.0f}% of conv->Large gap; " if closes is not None else '   ',
          f"fc_feat3-conv {row['fc_feat3-conv']['mean']:+.2f} {row['fc_feat3-conv']['ci95']}; "
          f"conv_vm-conv {row['conv_vm-conv']['mean']:+.2f} {row['conv_vm-conv']['ci95']}")

main = report[f'all{n}']
print(f'\ncollapsed (below Large - 20), all {n}:')
for m, lst in main['collapsed_below_large_minus20'].items():
    print(f'  {m:10s} {len(lst):2d}', ' '.join(f'{v}/{o}/{s}' for v, o, s in lst))
change = main['trunk3_vs_conv_collapses']
print('fc_trunk3 vs conv collapses: fixed', len(change['fixed']), [f'{v}/{o}/{s}' for v, o, s in change['fixed']],
      '| new', len(change['new']), [f'{v}/{o}/{s}' for v, o, s in change['new']])

print('\nfc_trunk3 vs conv, cases with |delta| > 3 (video/obj/switch: Large conv conv_vm fc_trunk3 delta):')
for k in keys:
    c = cases[k]
    d = c['fc_trunk3'] - c['conv']
    if abs(d) > 3:
        tag = 'H' if k[0] in HARD else ' '
        print(f"  {tag} {k[0]:>16s}/{k[1]}/{k[2]}: {c['base']:6.2f} {c['conv']:6.2f} {c['conv_vm']:6.2f} {c['fc_trunk3']:6.2f} {d:+7.2f}")

print('\nper video (mean over its cases): Large conv conv_vm fc_trunk3 | trunk3-conv')
videos = sorted({k[0] for k in keys})
per_video = {}
for vname in videos:
    ks = [k for k in keys if k[0] == vname]
    m = {x: float(np.mean([cases[k][x] for k in ks])) for x in METHODS}
    per_video[vname] = dict(cases=len(ks), **m)
    if abs(m['fc_trunk3'] - m['conv']) > args.video_min_delta:
        print(f"  {'H' if vname in HARD else ' '} {vname:>16s} n={len(ks)} {m['base']:6.2f} {m['conv']:6.2f} {m['conv_vm']:6.2f} {m['fc_trunk3']:6.2f} | {m['fc_trunk3'] - m['conv']:+6.2f}")

gap = sum(cases[k]['base'] - cases[k]['fc_trunk3'] for k in keys)
share = {v: sum(cases[k]['base'] - cases[k]['fc_trunk3'] for k in keys if k[0] == v) / gap for v in videos} if gap else {}
top = sorted(share.items(), key=lambda x: -x[1])[:8]
print('\nshare of the Large - fc_trunk3 gap (top 8 videos):', ', '.join(f'{v} {100 * s:.0f}%' for v, s in top))

report['per_video'] = per_video
report['gap_share_large_minus_trunk3'] = share
report['per_case'] = {'/'.join(map(str, k)): cases[k] for k in keys}
out = Path(args.output)
out.write_text(json.dumps(report, indent=1))
print('\nwrote', out)
