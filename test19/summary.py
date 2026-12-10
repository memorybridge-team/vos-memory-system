"""test19 report: arms a1/a2 against the continued-training control c0, with gates fixed in PROTOCOL.

  python3 summary.py protocol   write runs/protocol.json (before any J&F result exists)
  python3 summary.py            build runs/summary.json from the J&F cases and training reports
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / 'runs'
SIX = Path.home() / 'cmmt-six-direction-training/six-direction-jf-full.vzL8SW/runs/unseen'
PROMPT = Path.home() / 'vos-memory-system/test18/runs/prompt-compare'
COHORTS = ('paper-puma', 'full-m3')
ARMS = ('a1', 'a2')

PROTOCOL = {
    'question': 'Does training the conditioning (first-prompt) record harder close the gap that re-encoding '
                'the first prompt with Large (method 1) showed, without hurting M3-VOS?',
    'parent': 'six-direction Small->Large Transformer, sha256 7362501a...',
    'arms': {'c0': 'state loss, 3 more epochs (control)',
             'a1': 'state loss, conditioning records weighted (N_rest/N_cond on train = 13.30) so they carry half the loss',
             'a2': 'state loss + read matching through frozen Large on frame switch+1 with the conditioning record only'},
    'training': 'lr 1e-5, global batch 64, 3 epochs, seed 17, one seed; each arm selects its epoch by its own '
                'objective on the validation role (MOSEv2/LVOSv2), never on PUMaVOS or M3-VOS',
    'gates_vs_c0_all_required': [
        'G1 paper-puma: arm - c0 mean >= +2.0 and 95% CI lower > 0',
        'G2 full-m3: arm - c0 mean >= -0.5',
        'G3 paper-puma: 10-point failures (target - arm >= 10) <= c0 count',
        'G4 mechanism: validation conditioning state loss at the selected epoch < c0',
    ],
    'reported_not_gated': ['closure = (arm - TT) / (method1 - TT) per dataset, TT = parent, method1 from test18',
                           'arm - TT, arm - OLV, full-m3 10-point failures, c0 - TT (effect of extra training alone)'],
    'statistics': 'paired per switch case, video-cluster bootstrap 5000, seed 7, case-weighted ratio of sums',
    'multiplicity': 'two arms, no correction; exploratory, PUMaVOS and M3-VOS were evaluated many times before',
}


def clustered(by_video, f, samples=5000, seed=7):
    videos = sorted(by_video)
    sums = np.array([sum(f(r) for r in by_video[v]) for v in videos], dtype=float)
    counts = np.array([len(by_video[v]) for v in videos], dtype=float)
    draw = np.random.default_rng(seed).integers(0, len(videos), (samples, len(videos)))
    boot = sums[draw].sum(1) / counts[draw].sum(1)
    return dict(mean=float(sums.sum() / counts.sum()), ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                n=int(counts.sum()), videos=len(videos))


def rows(cohort):
    out = {}
    for path in sorted((RUNS / 'unseen' / cohort / 'small-to-large/cases').glob('*.json')):
        case = json.loads(path.read_text())
        six = json.loads((SIX / cohort / 'small-to-large/cases' / path.name).read_text())
        one = PROMPT / cohort / f"{case['video']}_{case['object']}.json"
        one = json.loads(one.read_text())['results'] if one.exists() else {}
        for label, sw in case['switches'].items():
            ref = six['switches'][label]
            for key in ('small', 'base'):
                if abs(sw[key]['JF'] - ref[key]['JF']) > 1e-9:
                    raise ValueError(f'{path.name} {label}: {key} differs from the six-direction run')
            row = {k: 100 * sw[k]['JF'] for k in ('c0', 'a1', 'a2')}
            row.update(TT=100 * ref['transformer']['JF'], OLV=100 * ref['original_last_visible']['JF'],
                       target=100 * sw['base']['JF'], source=100 * sw['small']['JF'])
            if label in one:
                row['method1'] = 100 * one[label]['native_prompt_spatial']['JF']
            out.setdefault(case['video'], []).append(row)
    return out


def validation(arm):
    report = json.loads((RUNS / arm / 'train/training_report.json').read_text())
    selected = next(h for h in report['history'] if h['epoch'] == report['selected_epoch'])['validation']
    return dict(epoch=report['selected_epoch'], conditioning=selected['conditioning']['state_loss'],
                nonconditioning=selected['nonconditioning']['state_loss'], all=selected['all']['state_loss'],
                **{k: v for k, v in selected.items() if k.startswith('test19')})


def failures(by_video, arm):
    return sum(r['target'] - r[arm] >= 10 for g in by_video.values() for r in g)


def main():
    if sys.argv[1:] == ['protocol']:
        path = RUNS / 'protocol.json'
        if path.exists() or any((RUNS / 'unseen').glob('*/small-to-large/cases/*.json')):
            raise SystemExit('protocol must be written once, before any J&F case exists')
        RUNS.mkdir(exist_ok=True)
        path.write_text(json.dumps(PROTOCOL, indent=1, ensure_ascii=False))
        print(hashlib.sha256(path.read_bytes()).hexdigest())
        return
    if json.loads((RUNS / 'protocol.json').read_text()) != PROTOCOL:
        raise SystemExit('protocol.json differs from PROTOCOL')
    data = {c: rows(c) for c in COHORTS}
    val = {a: validation(a) for a in ('c0', *ARMS)}
    result = dict(validation=val, cohorts={}, gates={})
    for cohort, by_video in data.items():
        both = {v: [r for r in g if 'method1' in r] for v, g in by_video.items()}
        both = {v: g for v, g in both.items() if g}
        stats = {}
        for arm in ('c0', *ARMS, 'TT', 'OLV', 'target', 'source'):
            stats[arm] = dict(jf=clustered(by_video, lambda r: r[arm])['mean'], failures10=failures(by_video, arm))
            for ref in ('c0', 'TT', 'OLV'):
                if arm != ref:
                    stats[arm]['minus_' + ref] = clustered(by_video, lambda r: r[arm] - r[ref])
            if both:
                gain = clustered(both, lambda r: r[arm] - r['TT'])['mean']
                full = clustered(both, lambda r: r['method1'] - r['TT'])['mean']
                stats[arm]['closure_vs_method1'] = gain / full if full else None
        result['cohorts'][cohort] = dict(cases=sum(map(len, by_video.values())), videos=len(by_video),
                                         method1_cases=sum(map(len, both.values())), arms=stats)
    for arm in ARMS:
        puma, m3 = result['cohorts']['paper-puma']['arms'][arm], result['cohorts']['full-m3']['arms'][arm]
        g = dict(G1=puma['minus_c0']['mean'] >= 2 and puma['minus_c0']['ci95'][0] > 0,
                 G2=m3['minus_c0']['mean'] >= -.5,
                 G3=puma['failures10'] <= result['cohorts']['paper-puma']['arms']['c0']['failures10'],
                 G4=val[arm]['conditioning'] < val['c0']['conditioning'])
        g['pass'] = all(g.values())
        result['gates'][arm] = g
    (RUNS / 'summary.json').write_text(json.dumps(result, indent=1))
    for cohort, c in result['cohorts'].items():
        print(cohort, c['cases'], 'cases')
        for arm, s in c['arms'].items():
            d = s.get('minus_c0', {})
            print(f"  {arm:7s} JF {s['jf']:6.2f}  -c0 {d.get('mean', 0):+6.2f} {d.get('ci95', '')}  "
                  f"fail10 {s['failures10']}  closure {s.get('closure_vs_method1')}")
    print(json.dumps(result['gates'], indent=1))


if __name__ == '__main__':
    main()
