import json, glob, sys
import numpy as np
S, DEC1 = sys.argv[1], sys.argv[2]
gt = {(c['dataset'], c['video'], int(c['object']), str(c['switch_pct'])): c for c in json.load(open(DEC1))['cases']}
DIRS = ['tiny-to-small','tiny-to-base_plus','tiny-to-large','small-to-base_plus','small-to-large','base_plus-to-large']
j1 = lambda r, m: r['trace'][m][0] if r['trace'][m] and r['trace'][m][0] is not None else np.nan
def zero_share(G, m):
    v = [np.mean([x == 0 for x in r['trace'][m] if x is not None]) for r in G]
    return 100*np.mean(v) if v else float('nan')
print("Contribution to the mean Translator - target gap (J&F points, all cases weighted equally)")
print(f"{'ds':10s} {'direction':19s} {'gap':>6s} | {'A1 n':>4s} {'A1':>6s} | {'A2 n':>4s} {'A2':>6s} | {'other':>6s}")
pool = {'A1': [], 'A2': []}
for ds in ['paper-puma', 'full-m3']:
    for dn in DIRS:
        rows = []
        for f in sorted(glob.glob(f'{S}/sixdir/unseen/{ds}/{dn}/cases/*.json')):
            d = json.load(open(f))
            for sw, r in d['switches'].items():
                if r.get('transformer', {}).get('JF') is None: continue
                rows.append((gt[(ds, d['video'], int(d['object']), sw)], r))
        N = len(rows); dd = lambda r: 100*(r['transformer']['JF'] - r['base']['JF'])
        A1 = [r for g, r in rows if dd(r) < -20 and j1(r,'small') < .5 and g['gt_switch'] and g['gt_next'] and j1(r,'base') >= .5]
        A2 = [r for g, r in rows if dd(r) < -20 and j1(r,'small') < .5 and g['gt_switch'] and g['gt_next'] and not j1(r,'base') >= .5]
        pool['A1'] += A1; pool['A2'] += A2
        gap = sum(dd(r) for _, r in rows)/N; c1 = sum(dd(r) for r in A1)/N; c2 = sum(dd(r) for r in A2)/N
        print(f"{ds:10s} {dn:19s} {gap:+6.2f} | {len(A1):4d} {c1:+6.2f} | {len(A2):4d} {c2:+6.2f} | {gap-c1-c2:+6.2f}")
print("\nShare of post-switch GT-visible frames with J = 0 (no overlap with the object at all):")
for k, G in pool.items():
    print(f"  {k} n={len(G):3d}: tf {zero_share(G,'transformer'):4.0f}%  src {zero_share(G,'small'):4.0f}%  olv {zero_share(G,'original_last_visible'):4.0f}%  tgt {zero_share(G,'base'):4.0f}%")
