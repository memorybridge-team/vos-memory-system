import json, glob, sys
import numpy as np
S, DEC1 = sys.argv[1], sys.argv[2]
gt = {}
for c in json.load(open(DEC1))['cases']:
    gt[(c['dataset'], c['video'], int(c['object']), str(c['switch_pct']))] = c
print('Dec 1 datasets:', sorted({k[0] for k in gt}), 'cases:', len(gt))
DIRS = ['tiny-to-small','tiny-to-base_plus','tiny-to-large','small-to-base_plus','small-to-large','base_plus-to-large']
j1 = lambda r, m: r['trace'][m][0] if r['trace'][m] and r['trace'][m][0] is not None else np.nan
print("inherited = tf-tgt < -20 and source J < .5 on the first GT-visible frame after the switch")
print("A = object visible at switch and switch+1 (source's belief was wrong while the object was in view)")
print("B = object hidden at switch or switch+1 (first scored frame comes later: a re-acquisition failure)")
tot = {'A': 0, 'B': 0, 'missing': 0}
rowsA_all = []
for ds in ['paper-puma', 'full-m3']:
    for dn in DIRS:
        A, B, miss = [], [], 0
        for f in sorted(glob.glob(f'{S}/sixdir/unseen/{ds}/{dn}/cases/*.json')):
            d = json.load(open(f))
            for sw, r in d['switches'].items():
                if r.get('transformer', {}).get('JF') is None: continue
                if not (100*(r['transformer']['JF'] - r['base']['JF']) < -20 and j1(r, 'small') < .5): continue
                g = gt.get((ds, d['video'], int(d['object']), sw))
                if g is None: miss += 1; continue
                (A if (g['gt_switch'] and g['gt_next']) else B).append((d['video'], d['object'], sw, r, g))
        tot['A'] += len(A); tot['B'] += len(B); tot['missing'] += miss
        rowsA_all += [(ds, dn) + x for x in A]
        def summ(G):
            if not G: return '   -'
            m = lambda k: 100*np.nanmean([j1(x[3], k) for x in G])
            jf = lambda k: 100*np.mean([x[3][k]['JF'] for x in G])
            return f"first-frame J tf {m('transformer'):4.1f} src {m('small'):4.1f} tgt {m('base'):4.1f} | J&F tf {jf('transformer'):4.1f} olv {jf('original_last_visible'):4.1f} tgt {jf('base'):4.1f}"
        print(f"{ds:10s} {dn:19s} A n={len(A):2d}  {summ(A)}")
        print(f"{'':30s} B n={len(B):2d}  {summ(B)}" + (f"  (no GT info: {miss})" if miss else ''))
print('totals', tot)
print('\nB cases (object hidden at the switch), Small-source directions:')
