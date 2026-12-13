import json, glob, sys
import numpy as np
S, DEC1 = sys.argv[1], sys.argv[2]
gt = {(c['dataset'], c['video'], int(c['object']), str(c['switch_pct'])): c for c in json.load(open(DEC1))['cases']}
DIRS = ['tiny-to-base_plus','tiny-to-large','small-to-base_plus','small-to-large','base_plus-to-large']
j1 = lambda r, m: r['trace'][m][0] if r['trace'][m] and r['trace'][m][0] is not None else np.nan
def kept(ds, dn):
    out = []
    for f in sorted(glob.glob(f'{S}/sixdir/unseen/{ds}/{dn}/cases/*.json')):
        d = json.load(open(f))
        for sw, r in d['switches'].items():
            if r.get('transformer', {}).get('JF') is None: continue
            g = gt[(ds, d['video'], int(d['object']), sw)]
            if g['gt_switch'] and g['gt_next'] and j1(r, 'small') < .5: continue
            out.append((d['video'], d['object'], sw, r))
    return out
d = lambda r: 100*(r['transformer']['JF'] - r['base']['JF'])
# 1. per-video concentration on PUMaVOS, pooled over Base+/Large-target directions
print("1) PUMaVOS, Base+/Large targets pooled: contribution of each video to the mean Translator-Target gap")
pool = [(dn,)+x for dn in DIRS for x in kept('paper-puma', dn)]
N = len(pool); byv = {}
for dn, v, o, sw, r in pool: byv[v] = byv.get(v, 0) + d(r)
tot = sum(byv.values())/N
for v, s in sorted(byv.items(), key=lambda t: t[1])[:8]: print(f"   {v:16s} {s/N:+6.2f}")
print(f"   total gap {tot:+.2f}; without the worst 4 videos {(sum(byv.values())-sum(sorted(byv.values())[:4]))/N:+.2f}; median case {np.median([d(x[4]) for x in pool]):+.2f}")
# 2. length and time profile
print("\n2) Post-switch length (scored frames) and gap by time since switch (Base+/Large targets, kept cases)")
BINS = [(0,1),(1,5),(5,15),(15,30),(30,100),(100,300),(300,None)]
for ds in ['paper-puma', 'full-m3']:
    rows = [x[3] for dn in DIRS for x in kept(ds, dn)]
    n = [r['transformer']['n'] for r in rows]
    prof = []
    for lo, hi in BINS:
        v = [np.mean([a-b for a, b in zip(r['trace']['transformer'][lo:hi], r['trace']['base'][lo:hi]) if a is not None and b is not None]) for r in rows if len(r['trace']['transformer']) > lo]
        prof.append(f"{100*np.mean(v):+5.1f}(n{len(v)})" if v else '   -')
    print(f"   {ds:10s} median length {np.median(n):5.0f}  | tf-tgt J by frames 1|2-5|6-15|16-30|31-100|101-300|300+: " + ' '.join(prof))
# 3. first-frame gap Translator vs source (translation error at the switch)
print("\n3) First frame after switch, kept cases: Translator J - source J  (how much is lost the moment memory is translated)")
for ds in ['paper-puma', 'full-m3']:
    for dn in DIRS:
        rows = [x[3] for x in kept(ds, dn)]
        v = np.array([j1(r,'transformer') - j1(r,'small') for r in rows]); v = v[~np.isnan(v)]
        print(f"   {ds:10s} {dn:19s} mean {100*v.mean():+5.1f}  share < -0.2: {100*(v < -.2).mean():4.1f}%")
