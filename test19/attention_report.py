"""Summarize runs/attention-share into runs/attention-share/report.json and print the main tables."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
IN = HERE / 'runs/attention-share'
SIX = Path.home() / 'cmmt-six-direction-training/six-direction-jf-full.vzL8SW/runs/unseen'
T19 = HERE / 'runs/unseen'
PROMPT = Path.home() / 'vos-memory-system/test18/runs/prompt-compare'
ARMS = ('target', 'TT', 'method1', 'a2')
SEG = ('cond', 'recent6', 'recent5', 'recent4', 'recent3', 'recent2', 'recent1', 'cond_ptr', 'other_ptr')
BINS = (('1-30', 0, 30), ('31-100', 30, 100), ('101-300', 100, 300), ('301+', 300, None))


def traces(group, video, obj, label):
    name = f'{video}_{obj}.json'
    six = json.loads((SIX / group / 'small-to-large/cases' / name).read_text())['switches'][label]['trace']
    t19 = json.loads((T19 / group / 'small-to-large/cases' / name).read_text())['switches'][label]['trace']
    one = json.loads((PROMPT / group / name).read_text())['results'][label]['trace']['native_prompt_spatial']
    return dict(target=t19['base'], TT=six['transformer'], method1=one, a2=t19['a2'])


def load():
    cases = []
    for path in sorted(IN.glob('*/*.json')):
        if path.name == 'report.json':
            continue
        meta = json.loads(path.read_text())
        group = path.parent.name
        arrays = np.load(path.with_suffix('.npz'))
        for label, sw in meta['switches'].items():
            j = traces(group, meta['case']['video'], meta['case']['object'], label)
            row = dict(group=group, video=meta['case']['video'], obj=meta['case']['object'], label=label,
                       reproduced={a: sw['arms'][a]['reproduced'] for a in ARMS},
                       jf={a: 100 * sw['arms'][a]['score']['JF'] for a in ARMS if sw['arms'][a]['score']['JF'] is not None},
                       shares={}, j={})
            for arm in ARMS:
                a = arrays[f'{label}/{arm}'].mean(1)  # average the 4 layers -> [frames, region, segment]
                row['shares'][arm] = a
                row['j'][arm] = np.array([np.nan if x is None else x for x in j[arm]], dtype=float)
                assert len(row['j'][arm]) == len(a), (path.name, label, arm)
            row['layers'] = {arm: arrays[f'{label}/{arm}'] for arm in ARMS}
            cases.append(row)
    return cases


def mean_share(cases, arm, region=0, select=None):
    """Frame-pooled mean share per segment; select(row, arm) -> boolean frame mask."""
    parts = []
    for r in cases:
        a = r['shares'][arm][:, region]
        m = np.ones(len(a), bool) if select is None else select(r, arm)
        parts.append(a[m])
    x = np.concatenate(parts) if parts else np.zeros((0, len(SEG)))
    return dict(frames=int(np.isfinite(x[:, 0]).sum()), **{s: float(np.nanmean(x[:, i])) if len(x) else None
                                                         for i, s in enumerate(SEG)})


def grouped(share):
    if share['frames'] == 0:
        return None
    rec = sum(share[f'recent{d}'] for d in range(1, 7))
    return dict(frames=share['frames'], cond=share['cond'], recent_all=rec, recent1=share['recent1'],
                recent2_6=rec - share['recent1'], cond_ptr=share['cond_ptr'], other_ptr=share['other_ptr'])


def window(lo, hi):
    def select(r, arm):
        m = np.zeros(len(r['shares'][arm]), bool)
        m[lo:hi] = True
        return m
    return select


def state(kind):
    def select(r, arm):
        j = r['j'][arm]
        if kind == 'tracking':
            return np.nan_to_num(j, nan=-1) >= .5
        return np.isfinite(j) & (j < .1)
    return select


def main():
    cases = load()
    report = dict(cases=len(cases), reproduced={a: sum(bool(r['reproduced'][a]) for r in cases) for a in ARMS})
    print('switch cases', len(cases), 'reproduced J&F', report['reproduced'])
    for group in ('paper-puma', 'full-m3'):
        sub = [r for r in cases if r['group'] == group]
        if not sub:
            continue
        g = report.setdefault(group, {})
        g['cases'] = len(sub)
        print(f'\n## {group} ({len(sub)} switch cases)')
        print(f"{'arm':8s} {'region':7s} {'cond':>6s} {'recent':>6s} {'rec1':>6s} {'rec2-6':>6s} {'condP':>6s} {'ptrs':>6s}")
        for arm in ARMS:
            for region, name in ((0, 'all'), (1, 'object')):
                s = grouped(mean_share(sub, arm, region))
                g.setdefault('overall', {}).setdefault(arm, {})[name] = s
                print(f"{arm:8s} {name:7s} {s['cond']:6.3f} {s['recent_all']:6.3f} {s['recent1']:6.3f} {s['recent2_6']:6.3f} {s['cond_ptr']:6.3f} {s['other_ptr']:6.3f}")
        print('cond share (all queries) by frames after switch')
        for arm in ARMS:
            vals = {}
            for name, lo, hi in BINS:
                s = grouped(mean_share(sub, arm, 0, window(lo, hi)))
                vals[name] = s
            g.setdefault('time_bins', {})[arm] = vals
            print(f"  {arm:8s} " + '  '.join(f"{k} {v['cond']:.3f}" if v else f'{k} -' for k, v in vals.items()))
        print('cond share (object queries) by tracking state of the same arm')
        for arm in ARMS:
            vals = {k: grouped(mean_share(sub, arm, 1, state(k))) for k in ('tracking', 'lost')}
            g.setdefault('by_state', {})[arm] = vals
            print(f"  {arm:8s} " + '  '.join(f"{k} {v['cond']:.3f} (n={v['frames']})" if v else f'{k} -' for k, v in vals.items()))
        # Per case: does a translated first record get less attention, and does that track method1's gain?
        diffs, gains = [], []
        for r in sub:
            c_tt = np.nanmean(r['shares']['TT'][:, 0, 0])
            c_one = np.nanmean(r['shares']['method1'][:, 0, 0])
            if 'method1' in r['jf'] and 'TT' in r['jf']:
                diffs.append(c_one - c_tt)
                gains.append(r['jf']['method1'] - r['jf']['TT'])
        if len(diffs) > 2:
            rank = lambda x: np.argsort(np.argsort(x))
            rho = float(np.corrcoef(rank(np.array(diffs)), rank(np.array(gains)))[0, 1])
            g['method1_minus_TT'] = dict(cond_share_mean=float(np.mean(diffs)), share_positive=int(np.sum(np.array(diffs) > 0)),
                                         n=len(diffs), spearman_vs_jf_gain=rho)
            print(f"method1 - TT cond share per case: mean {np.mean(diffs):+.3f}, >0 in {np.sum(np.array(diffs) > 0)}/{len(diffs)}, "
                  f"Spearman vs J&F gain {rho:+.2f}")
        per_layer = {arm: np.nanmean(np.concatenate([r['layers'][arm][:, :, 0, 0] for r in sub]), 0).tolist() for arm in ARMS}
        g['cond_by_layer'] = per_layer
        print('cond share by layer (all queries):', {a: [round(x, 3) for x in v] for a, v in per_layer.items()})
    (IN / 'report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
