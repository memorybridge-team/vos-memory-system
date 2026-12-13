import json, glob, sys
import numpy as np
S, DEC1 = sys.argv[1], sys.argv[2]
gt = {(c['dataset'], c['video'], int(c['object']), str(c['switch_pct'])): c for c in json.load(open(DEC1))['cases']}
DIRS = ['tiny-to-small','tiny-to-base_plus','tiny-to-large','small-to-base_plus','small-to-large','base_plus-to-large']
j1 = lambda r, m: r['trace'][m][0] if r['trace'][m] and r['trace'][m][0] is not None else np.nan
A = []
for ds in ['paper-puma', 'full-m3']:
    for dn in DIRS:
        for f in sorted(glob.glob(f'{S}/sixdir/unseen/{ds}/{dn}/cases/*.json')):
            d = json.load(open(f))
            for sw, r in d['switches'].items():
                if r.get('transformer', {}).get('JF') is None: continue
                g = gt[(ds, d['video'], int(d['object']), sw)]
                if 100*(r['transformer']['JF'] - r['base']['JF']) < -20 and j1(r, 'small') < .5 and g['gt_switch'] and g['gt_next']:
                    A.append((ds, dn, d['video'], d['object'], sw, r))
n = len(A)
tf1 = np.array([j1(x[5], 'transformer') for x in A]); src1 = np.array([j1(x[5], 'small') for x in A]); tg1 = np.array([j1(x[5], 'base') for x in A])
olv = np.array([x[5]['original_last_visible']['JF'] for x in A]); tg = np.array([x[5]['base']['JF'] for x in A]); tf = np.array([x[5]['transformer']['JF'] for x in A])
print(f"A cases: {n}")
print(f"  first frame after switch: |tf J - src J| < .10 in {np.mean(abs(tf1-src1) < .10):.0%}; tf J > src J + .20 (translation rescued it) in {np.mean(tf1 > src1 + .20):.0%}")
print(f"  target-only J >= .5 on that frame in {np.mean(tg1 >= .5):.0%}")
print(f"  OLV J&F also >20 below target in {np.mean(100*(olv-tg) < -20):.0%}; OLV beats tf by >20 in {np.mean(100*(olv-tf) > 20):.0%}")
print(f"  distinct videos: {len({(x[0], x[2]) for x in A})}")
