import json, random, sys
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
mode = sys.argv[1]
cohorts = json.loads((root/'cohorts.json').read_text())
methods = ('small','base','direct','ridge','transformer','original_last_visible')
directions = ('tiny-to-small','tiny-to-base_plus','tiny-to-large',
              'small-to-base_plus','small-to-large','base_plus-to-large')
report={}
for name in ('paper-puma', 'paper-m3' if mode=='paper' else 'full-m3'):
    cohort = cohorts[name]
    expected = {(c['video'], c['object']):c for c in cohort['cases']}
    report[name]={}
    reference=None
    for direction in directions:
        paths=(root/'runs/unseen'/name/direction/'cases').glob('*.json')
        observed={}
        for p in paths:
            c=json.loads(p.read_text())
            key=c['video'], c['object']
            e=expected[key]
            if key in observed or any(c[k]!=e[k] for k in ('start','end')) or {k:v['switch'] for k,v in c['switches'].items()}!=e['switches']:
                raise ValueError(f'Case manifest mismatch: {p}')
            observed[key]=c
        if observed.keys()!=expected.keys():
            raise ValueError(f'Missing cases in {name}/{direction}: {expected.keys()-observed.keys()}')
        coverage={}
        results={}
        for switch in map(str,cohort['fractions']):
            rows=[]
            for key,c in sorted(observed.items()):
                m=c['switches'][switch]
                counts={m[k]['n'] for k in methods}
                if len(counts)!=1:
                    raise ValueError(f'Frame count mismatch: {name}/{direction}/{key}/{switch}')
                n=counts.pop()
                coverage[key,switch]=n
                if n:
                    rows.append((key[0],m))
            if not rows:
                raise ValueError(f'No scored cases: {name}/{direction}/{switch}')
            stats={k:{v:100*mean(r[k][v] for _,r in rows) for v in ('J','F','JF')} for k in methods}
            by_video={}
            for video,r in rows:
                by_video.setdefault(video,[]).append(100*(r['transformer']['JF']-r['ridge']['JF']))
            clusters=list(by_video.values())
            rng=random.Random(7)
            boot=sorted(mean(x for group in rng.choices(clusters,k=len(clusters)) for x in group)
                        for _ in range(5000))
            results[switch]=dict(scores=stats,videos=len(clusters),cases=len(rows),unscored=len(expected)-len(rows),
                transformer_minus_ridge=stats['transformer']['JF']-stats['ridge']['JF'],
                delta_clustered_ci95=[boot[124],boot[4874]])
        if reference is not None and reference!=coverage:
            raise ValueError(f'Direction coverage mismatch: {name}/{direction}')
        reference=coverage
        report[name][direction]=results
p=root/f'summary-{mode}.json'
tmp=p.with_suffix('.tmp')
tmp.write_text(json.dumps(report,indent=2)+'\n')
tmp.replace(p)
print(p)
