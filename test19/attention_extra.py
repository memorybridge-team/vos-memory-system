"""Follow-ups to attention_report.py: state-matched method1 vs TT cond share, and late re-acquisition frames."""
import json

import numpy as np

from attention_report import ARMS, HERE, IN, load

LATE = {('half_face_1', 1, '25'), ('half_face_1', 1, '50'), ('half_face_1', 1, '75'), ('half_face_2', 1, '50'),
        ('nails', 1, '50'), ('nails', 1, '75'), ('vlog', 1, '50'), ('vlog', 3, '75')}


def rho(x, y):
    r = lambda v: np.argsort(np.argsort(v))
    return float(np.corrcoef(r(np.array(x)), r(np.array(y)))[0, 1])


def nm(a, m):
    return float(np.nanmean(a[m])) if m.any() else np.nan


def matched(sub):
    out = {}
    early, both, gains = [], [], []
    for r in sub:
        c_tt, c_one = r['shares']['TT'][:, 0, 0], r['shares']['method1'][:, 0, 0]
        j_tt, j_one = np.nan_to_num(r['j']['TT'], nan=-1), np.nan_to_num(r['j']['method1'], nan=-1)
        n = len(c_tt)
        m30 = np.zeros(n, bool); m30[:30] = True
        mb = (j_tt >= .5) & (j_one >= .5)
        early.append(nm(c_one, m30) - nm(c_tt, m30))
        both.append(nm(c_one, mb) - nm(c_tt, mb))
        gains.append(r['jf']['method1'] - r['jf']['TT'])
    e, b, g = np.array(early), np.array(both), np.array(gains)
    ok = np.isfinite(b)
    out['first30'] = dict(mean=float(np.mean(e)), positive=int((e > 0).sum()), n=len(e), spearman_vs_gain=rho(e, g))
    out['both_tracking'] = dict(mean=float(np.mean(b[ok])), positive=int((b[ok] > 0).sum()), n=int(ok.sum()),
                                spearman_vs_gain=rho(b[ok], g[ok]))
    return out


def late(cases):
    rows = []
    for r in cases:
        if (r['video'], r['obj'], r['label']) not in LATE:
            continue
        jt = np.nan_to_num(r['j']['target'], nan=-1)
        jtt = np.nan_to_num(r['j']['TT'], nan=-1)
        lost_all = (jt < .1) & (jt >= 0) & (jtt < .1) & (jtt >= 0)   # object visible, everyone lost it
        refound = (jt >= .5) & (jtt < .1) & (jtt >= 0)                 # target has it again, TT does not
        row = dict(case=f"{r['video']}_{r['obj']}@{r['label']}", lost_frames=int(lost_all.sum()), refound_frames=int(refound.sum()))
        for arm in ARMS:
            obj = r['shares'][arm][:, 1, 0]
            row[arm] = dict(lost=nm(obj, lost_all), refound=nm(obj, refound))
        rows.append(row)
    return rows


def main():
    cases = load()
    rep = {}
    for group in ('paper-puma', 'full-m3'):
        rep[group] = matched([r for r in cases if r['group'] == group])
        print(group, json.dumps(rep[group]))
    rep['late_reacquisition'] = late(cases)
    print('late re-acquisition: object-query cond share (lost = all lost; refound = target J>=.5, TT J<.1)')
    for row in rep['late_reacquisition']:
        print(f"  {row['case']:18s} lost n={row['lost_frames']:4d} " +
              ' '.join(f"{a}={row[a]['lost']:.3f}" for a in ARMS) +
              f" | refound n={row['refound_frames']:4d} " + ' '.join(f"{a}={row[a]['refound']:.3f}" for a in ARMS))
    for key in ('lost', 'refound'):
        print(' mean', key, {a: round(float(np.nanmean([row[a][key] for row in rep['late_reacquisition']])), 3) for a in ARMS})
    (IN / 'report_extra.json').write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
