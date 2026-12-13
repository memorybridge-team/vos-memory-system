import json, glob, os
from pathlib import Path
import statistics as st
T19 = Path.home()/'vos-memory-system/test19/runs/unseen/paper-puma/small-to-large/cases'
SIX = Path.home()/'cmmt-six-direction-training/six-direction-jf-full.vzL8SW/runs/unseen/paper-puma/small-to-large/cases'
PC = Path.home()/'vos-memory-system/test18/runs/prompt-compare/paper-puma'
rows = []
for f in sorted(T19.glob('*.json')):
    c = json.load(open(f)); six = json.load(open(SIX/f.name)); pc = json.load(open(PC/f"{c['video']}_{c['object']}.json"))['results']
    for lab, sw in c['switches'].items():
        r6 = six['switches'][lab]; p = pc[lab]
        tr = sw['trace']; a2 = tr['a2']; tgt = tr['base']; one = p['trace']['native_prompt_spatial']; tt = r6['trace']['transformer']
        assert len(one) == len(a2) == len(tt)
        def win(x, a, b): s = x[a:b]; return 100*sum(s)/len(s) if s else None
        # first frame (after switch) where arm trails target by >0.3 for 5 frames in a row
        def onset(x):
            run = 0
            for i, (u, v) in enumerate(zip(x, tgt)):
                run = run + 1 if v - u > .3 else 0
                if run == 5: return i - 4
            return None
        rows.append(dict(video=c['video'], obj=c['object'], lab=lab, sw=sw['switch'], n=len(a2), lastvis=sw['last_visible'],
            tgt=100*sw['base']['JF'], src=100*sw['small']['JF'], tt=100*r6['transformer']['JF'], a2=100*sw['a2']['JF'],
            one=100*p['native_prompt_spatial']['JF'], olv=100*r6['original_last_visible']['JF'],
            a2_f1=100*a2[0], one_f1=100*one[0], tt_f1=100*tt[0], tgt_f1=100*tgt[0],
            a2_30=win(a2,0,30), one_30=win(one,0,30), tt_30=win(tt,0,30), tgt_30=win(tgt,0,30),
            a2_on=onset(a2), tt_on=onset(tt), one_on=onset(one)))
F = lambda r, k: r['tgt'] - r[k] >= 10
print('cases', len(rows), 'TT fail', sum(F(r,'tt') for r in rows), 'A2 fail', sum(F(r,'a2') for r in rows), '① fail', sum(F(r,'one') for r in rows))
groups = {'remaining (TT&A2 fail)': [r for r in rows if F(r,'tt') and F(r,'a2')],
          'rescued by A2': [r for r in rows if F(r,'tt') and not F(r,'a2')],
          'new A2 fail': [r for r in rows if not F(r,'tt') and F(r,'a2')]}
hdr = f"{'video':16s}{'sw':>4s}{'n':>5s} {'tgt':>5s} {'src':>5s} {'TT':>5s} {'A2':>5s} {'①':>5s} {'OLV':>5s} | f1: TT  A2  ①  tgt | 30: TT  A2  ①  tgt | onset TT A2 ①"
for g, rs in groups.items():
    print(f'\n## {g}: {len(rs)}'); print(hdr)
    for r in sorted(rs, key=lambda r: (r['video'], int(r['lab']))):
        print(f"{r['video'][:15]:16s}{r['lab']:>4s}{r['n']:5d} {r['tgt']:5.1f} {r['src']:5.1f} {r['tt']:5.1f} {r['a2']:5.1f} {r['one']:5.1f} {r['olv']:5.1f} |"
              f" {r['tt_f1']:4.0f}{r['a2_f1']:4.0f}{r['one_f1']:4.0f}{r['tgt_f1']:4.0f} | {r['tt_30']:4.0f}{r['a2_30']:4.0f}{r['one_30']:4.0f}{r['tgt_30']:4.0f} | {str(r['tt_on']):>5s}{str(r['a2_on']):>5s}{str(r['one_on']):>5s}"
              + ('  hidden@sw' if r['lastvis'] != r['sw'] else ''))
# per-video summary
print('\n## per video (mean over switches): tgt TT A2 ① | A2 fails')
vids = sorted({r['video'] for r in rows})
for v in vids:
    rs = [r for r in rows if r['video']==v]
    m = lambda k: st.mean(r[k] for r in rs)
    print(f"{v:16s} {m('tgt'):5.1f} {m('tt'):5.1f} {m('a2'):5.1f} {m('one'):5.1f} | {sum(F(r,'a2') for r in rs)}/{len(rs)}")
json.dump(rows, open(Path.home()/'vos-memory-system/test19/runs/a2_puma_cases.json','w'), indent=0)
