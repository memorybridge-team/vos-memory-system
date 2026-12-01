"""Audit byte-identical RGBs in test videos against the manifest's training/development videos."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

from prepare import OUT,paths
from build_manifest import digest,write_json

def main():
    cases=json.loads((OUT/'plan.json').read_text())['cases']
    old=json.loads((OUT.parent/'manifest.json').read_text())['videos']
    def target(r):
        fs=paths(r)
        return r['dataset']+'/'+r['video'],[(p.stat().st_size,digest(p)) for p in fs]
    with ThreadPoolExecutor(max_workers=6) as pool:
        tests=dict(pool.map(target,cases))
    sizes={n for seq in tests.values() for n,_ in seq}
    lookup={h for seq in tests.values() for _,h in seq}
    seen=defaultdict(set)
    exposed=defaultdict(set)
    total=Counter()
    def compare(r):
        fs=paths(r)
        hits=set()
        used=set()
        assert len(fs)==r['n']
        for i,p in enumerate(fs):
            if p.stat().st_size in sizes:
                h=digest(p)
                if h in lookup:
                    hits.add(h)
                    if r['first']<=i and (r['role']=='validation' or i<=r['last']):
                        used.add(h)
        return r,len(fs),hits,used
    with ThreadPoolExecutor(max_workers=6) as pool:
        for r,n,hits,used in pool.map(compare,old):
            role=r['role'];total[role]+=n
            ref=role+'/'+r['dataset']+'/'+r['video']
            for h in hits:
                seen[h].add(ref)
            for h in used:
                exposed[h].add(ref)
    rows={}
    groups={}
    for ds in sorted({r['dataset'] for r in cases}):
        ds_sets=[]
        owners=defaultdict(set)
        for k,seq in tests.items():
            name=k.split('/',1)[1]
            if not k.startswith(ds+'/'):
                continue
            for _,h in seq:
                owners[h].add(name)
            ds_sets.append({name})
            refs=set()
            for _,h in seq:
                refs.update(seen.get(h,()))
            rows[k]=dict(frames=len(seq),matched=sum(h in seen for _,h in seq),
                         training_or_dev_seen=sum(h in exposed for _,h in seq),
                         refs=sorted(refs),matched_train=sum(any(r.startswith('train/') for r in seen.get(h,())) for _,h in seq))
        for group in owners.values():
            if len(group)>1:
                connected=[g for g in ds_sets if g&group]
                merged=set.union(*connected)
                ds_sets=[g for g in ds_sets if not g&merged]+[merged]
        groups[ds]=sorted(sorted(g) for g in ds_sets)
    out=dict(training_and_dev_frames=dict(total),tested={k:len(v) for k,v in tests.items()},
             rows=rows,test_rgb_clusters=groups,plan=digest(OUT/'plan.json'),manifest=digest(OUT.parent/'manifest.json'))
    write_json(OUT/'all_frame_audit.json',out)
if __name__=='__main__':
    main()
