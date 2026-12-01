"""Score-independent overlap checks on supplied RGB files."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from prepare import OUT,paths
from build_manifest import write_json,digest

def fingerprints(row):
    frames=paths(row)
    hashes=[digest(frames[i]) for i in sorted({0,len(frames)//2,len(frames)-1})]
    return row['video'],hashes

def main():
    rows=json.loads((OUT/'plan.json').read_text())['cases']
    manifest=json.loads((OUT.parent/'manifest.json').read_text())
    trained=[r for r in manifest['videos'] if r['dataset']=='MOSEv2']
    cases=[r for r in rows if r['dataset']=='MOSEv2']
    with ThreadPoolExecutor(max_workers=8) as pool:
        known=dict(pool.map(fingerprints,trained))
        new=dict(pool.map(fingerprints,cases))
    old_hashes=defaultdict(set)
    for v,hashes in known.items():
        for h in hashes:
            old_hashes[h].add(v)
    hits={v:sorted({other for h in hs for other in old_hashes.get(h,())}) for v,hs in new.items()}
    hits={v:others for v,others in hits.items() if others}
    # Each exact RGB common to two PUMaVOS sequences links them for cluster sensitivity.
    by_hash=defaultdict(set)
    puma=[r for r in rows if r['dataset']=='PUMaVOS']
    def sequence(row):
        return row['video'],{digest(p) for p in paths(row)}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for v,hashes in pool.map(sequence,puma):
            for h in hashes:
                by_hash[h].add(v)
    groups=[{r['video']} for r in puma]
    for names in by_hash.values():
        if len(names)>1:
            connected=[g for g in groups if g & names]
            merged=set.union(*connected)
            groups=[g for g in groups if not g & merged]+[merged]
    write_json(OUT/'source_audit.json',dict(mose_train_dev=len(trained),mose_test=len(cases),
               test_ids_overlapping=sorted(set(known)&set(new)),sampled_rgb_overlaps=hits,
               puma_groups=sorted(sorted(g) for g in groups),
               puma_shared_exact_rgb=sum(len(v)>1 for v in by_hash.values())))

if __name__=='__main__':
    main()
