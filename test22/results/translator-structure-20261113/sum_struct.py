"""Paired, video-bootstrapped J&F for the structure study; joins new tags with tfjf_*/ftjf_* (same cases)."""
import json, random, sys
from pathlib import Path
OLD = Path('/workspace/cmmt-design-review-20261104/runs/unseen')
NEW = Path('/workspace/translator-structure-20261113/unseen')


def load(root, tag):
    out = {}
    for f in (root / tag / 'cases').glob('*.json'):
        d = json.loads(f.read_text())
        for fr, s in d['switches'].items():
            for k, v in s.items():
                if isinstance(v, dict) and v.get('JF') is not None:
                    out[(d['video'], d['object'], fr, k)] = v['JF'] * 100
    return out


def boot(pairs, n=4000):
    vids = sorted({v for v, _ in pairs}); by = {v: [x for w, x in pairs if w == v] for v in vids}
    m = sum(x for _, x in pairs) / len(pairs); rs = []; rng = random.Random(0)
    for _ in range(n):
        xs = [x for v in (rng.choice(vids) for _ in vids) for x in by[v]]
        rs.append(sum(xs) / len(xs))
    rs.sort(); return m, rs[int(.025 * n)], rs[int(.975 * n)]


tags = dict(pumavos=sys.argv[1].split(','), m3vos=sys.argv[2].split(',')) if len(sys.argv) > 2 else dict(pumavos=['diag_pumavos'], m3vos=[])
for ds in ('pumavos', 'm3vos'):
    a = load(OLD, f'tfjf_{ds}')
    a.update({k: v for k, v in load(OLD, f'ftjf_{ds}').items() if k[3] in ('ft', 'ftt')})
    new = {}
    for t in tags[ds]:
        if t:
            new.update(load(NEW, t))
    check = [(k, v, a[k]) for k, v in new.items() if k[3] in ('small', 'base', 'ftt') and k in a]
    bad = [c for c in check if abs(c[1] - c[2]) > 1e-6]
    methods = sorted({k[3] for k in new} - {'small', 'base', 'ftt'})
    if not methods:
        continue
    for k, v in new.items():
        if k[3] not in ('small', 'base', 'ftt'):
            a[k] = v
    print(f'== {ds}: reproduced small/base/ftt {len(check) - len(bad)}/{len(check)}')
    for fr in sorted({k[2] for k in new}):
        keys = sorted({k[:2] for k in new if k[2] == fr and all((k[0], k[1], fr, m) in a for m in methods + ['ftt', 'small', 'base'])})
        line = ' | '.join(f"{m} {sum(a[(v, o, fr, m)] for v, o in keys) / len(keys):.2f}" for m in ['small', 'base', 'tf', 'ftt'] + methods if all((v, o, fr, m) in a for v, o in keys))
        print(f'{fr}% n={len(keys)} {line}')
        for m in methods:
            for ref in ('ftt', 'base', 'small'):
                pairs = [(v, a[(v, o, fr, m)] - a[(v, o, fr, ref)]) for v, o in keys]
                mu, lo, hi = boot(pairs)
                wins = sum(x > 0 for _, x in pairs); losses = sum(x < 0 for _, x in pairs)
                print(f'   {m}-{ref}: {mu:+.2f} [{lo:+.2f},{hi:+.2f}] wins {wins} losses {losses}')
