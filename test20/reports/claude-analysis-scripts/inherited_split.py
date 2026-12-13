import json, glob, sys
import numpy as np
S, DEC1 = sys.argv[1], sys.argv[2]
gt = {(c['dataset'], c['video'], int(c['object']), str(c['switch_pct'])): c for c in json.load(open(DEC1))['cases']}
DIRS = ['tiny-to-small','tiny-to-base_plus','tiny-to-large','small-to-base_plus','small-to-large','base_plus-to-large']
j1 = lambda r, m: r['trace'][m][0] if r['trace'][m] and r['trace'][m][0] is not None else np.nan
BINS = [(0,1),(1,5),(5,15),(15,30),(30,None)]
def binm(G, m, lo, hi):
    v = [np.mean([x for x in r['trace'][m][lo:hi] if x is not None]) for r in G if [x for x in r['trace'][m][lo:hi] if x is not None]]
    return 100*np.mean(v) if v else float('nan')
groups = {'A1 target right, source wrong at switch': {}, 'A2 both wrong at switch': {}}
for ds in ['paper-puma', 'full-m3']:
    for dn in DIRS:
        for f in sorted(glob.glob(f'{S}/sixdir/unseen/{ds}/{dn}/cases/*.json')):
            d = json.load(open(f))
            for sw, r in d['switches'].items():
                if r.get('transformer', {}).get('JF') is None: continue
                g = gt[(ds, d['video'], int(d['object']), sw)]
                if 100*(r['transformer']['JF'] - r['base']['JF']) < -20 and j1(r, 'small') < .5 and g['gt_switch'] and g['gt_next']:
                    key = 'A1 target right, source wrong at switch' if j1(r, 'base') >= .5 else 'A2 both wrong at switch'
                    groups[key].setdefault(ds, []).append((dn, d['video'], r))
for name, by in groups.items():
    print(f'\n### {name}')
    for ds, L in by.items():
        G = [x[2] for x in L]
        print(f"  {ds:10s} n={len(G):3d} ({len({x[1] for x in L})} videos)  J&F: tf {100*np.mean([r['transformer']['JF'] for r in G]):4.1f}  src {100*np.mean([r['small']['JF'] for r in G]):4.1f}  olv {100*np.mean([r['original_last_visible']['JF'] for r in G]):4.1f}  tgt {100*np.mean([r['base']['JF'] for r in G]):4.1f}")
        for m, lab in [('transformer','tf'), ('small','src'), ('original_last_visible','olv'), ('base','tgt')]:
            print(f"      {lab:4s} J by frame after switch (1 | 2-5 | 6-15 | 16-30 | 31+): " + ' | '.join(f"{binm(G, m, lo, hi):5.1f}" for lo, hi in BINS))
        per_dir = {}
        for dn, v, r in L: per_dir[dn] = per_dir.get(dn, 0) + 1
        print('      per direction:', per_dir)
