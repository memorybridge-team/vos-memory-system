import json, random
from pathlib import Path
R = Path('/workspace/cmmt-design-review-20261104/runs/unseen')
def load(tag):
    out = {}
    for f in (R / tag / 'cases').glob('*.json'):
        d = json.loads(f.read_text())
        for fr, s in d['switches'].items():
            for k, v in s.items():
                if isinstance(v, dict) and 'JF' in v:
                    out[(d['video'], d['object'], fr, k)] = v['JF'] * 100
    return out
def boot(pairs, n=4000):
    vids = sorted({v for v, _ in pairs}); by = {v: [x for w, x in pairs if w == v] for v in vids}
    m = sum(x for _, x in pairs) / len(pairs); rs = []
    rng = random.Random(0)
    for _ in range(n):
        xs = [x for v in (rng.choice(vids) for _ in vids) for x in by[v]]
        rs.append(sum(xs) / len(xs))
    rs.sort(); return m, rs[int(.025 * n)], rs[int(.975 * n)]
for ds in ('pumavos', 'm3vos'):
    a = load(f'tfjf_{ds}'); b = load(f'ftjf_{ds}'); a.update({k: v for k, v in b.items() if k[3] in ('ft', 'ftt')})
    frs = sorted({k[2] for k in a})
    print('==', ds, 'cases', len({k[:2] for k in b}))
    for fr in frs:
        keys = {k[:2] for k in a if k[2] == fr and k[3] == 'ft' and (k[0], k[1], fr, 'ftt') in a and (k[0], k[1], fr, 'tf') in a}
        line = []
        for m in ('small', 'base', 'olv', 'ridgenew', 'tf', 'ft', 'ftt'):
            xs = [a[(v, o, fr, m)] for v, o in keys if (v, o, fr, m) in a]
            line.append(f'{m} {sum(xs)/len(xs):.2f}' if xs else f'{m} -')
        print(fr, len(keys), ' | '.join(line))
        for x, y in (('ft', 'tf'), ('ftt', 'tf'), ('ftt', 'ft'), ('ft', 'base'), ('ftt', 'base'), ('ftt', 'small')):
            pairs = [(v, a[(v, o, fr, x)] - a[(v, o, fr, y)]) for v, o in keys if (v, o, fr, y) in a]
            m, lo, hi = boot(pairs); print(f'   {x}-{y}: {m:+.2f} [{lo:+.2f},{hi:+.2f}] n={len(pairs)}')
