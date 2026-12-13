import json, glob, sys
import numpy as np
S, DEC1 = sys.argv[1], sys.argv[2]
gt = {(c['dataset'], c['video'], int(c['object']), str(c['switch_pct'])): c for c in json.load(open(DEC1))['cases']}
DIRS = ['tiny-to-small','tiny-to-base_plus','tiny-to-large','small-to-base_plus','small-to-large','base_plus-to-large']
M = ['small','base','ridge','transformer','original_last_visible']
j1 = lambda r, m: r['trace'][m][0] if r['trace'][m] and r['trace'][m][0] is not None else np.nan
rng = np.random.default_rng(0)
def ci(rows, a, b, B=5000):
    vids = sorted({v for v, _ in rows}); by = {v: [] for v in vids}
    for v, r in rows: by[v].append(100*(r[a]['JF']-r[b]['JF']))
    s = np.array([sum(by[v]) for v in vids]); c = np.array([len(by[v]) for v in vids])
    idx = rng.integers(0, len(vids), (B, len(vids))); est = s[idx].sum(1)/c[idx].sum(1)
    return s.sum()/c.sum(), np.percentile(est, 2.5), np.percentile(est, 97.5)
for ds in ['paper-puma', 'full-m3']:
    print(f"\n### {ds}")
    print(f"{'direction':19s} {'sw':>3s} {'kept':>7s} {'src':>6s} {'tgt':>6s} {'ridge':>6s} {'tf':>6s} {'olv':>6s} | {'tf-tgt [95% CI]':>23s} | {'tf-ridge [95% CI]':>23s} | {'tf-olv [95% CI]':>23s}")
    for dn in DIRS:
        rows = []
        for f in sorted(glob.glob(f'{S}/sixdir/unseen/{ds}/{dn}/cases/*.json')):
            d = json.load(open(f))
            for sw, r in d['switches'].items():
                if r.get('transformer', {}).get('JF') is None: continue
                g = gt[(ds, d['video'], int(d['object']), sw)]
                lost = g['gt_switch'] and g['gt_next'] and j1(r, 'small') < .5
                rows.append((sw, d['video'], r, lost))
        sws = ['25','50','75','all'] if ds == 'paper-puma' else ['50']
        for sw in sws:
            sub = [(v, r) for s, v, r, lost in rows if (sw == 'all' or s == sw)]
            keep = [(v, r) for s, v, r, lost in rows if (sw == 'all' or s == sw) and not lost]
            mean = lambda m: 100*np.mean([r[m]['JF'] for _, r in keep])
            f3 = lambda a, b: "{:+6.2f} [{:+6.2f},{:+6.2f}]".format(*ci(keep, a, b))
            print(f"{dn:19s} {sw:>3s} {len(keep):3d}/{len(sub):<3d} {mean('small'):6.2f} {mean('base'):6.2f} {mean('ridge'):6.2f} {mean('transformer'):6.2f} {mean('original_last_visible'):6.2f} | {f3('transformer','base')} | {f3('transformer','ridge')} | {f3('transformer','original_last_visible')}")
