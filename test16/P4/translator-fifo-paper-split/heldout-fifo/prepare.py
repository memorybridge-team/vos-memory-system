"""Freeze test videos, prompt schedule and cohorts before inference."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import sys
import numpy as np
from PIL import Image

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from build_manifest import DATA,FROZEN,PINNED_SPLIT,digest,write_json

VOST=Path('/workspace/j700qtcgrg/datasets/VOST/extracted/VOST')
SALT='cutie-heldout-20261201'


def paths(row):
    def order(p):
        return int(re.search(r'(\d+)$',p.stem).group(1))
    return sorted((p for p in Path(row['rgb']).iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png')),key=order)


def decode(row,p):
    with Image.open(p) as im:
        a=np.array(im)
    assert a.ndim==2
    if row['dataset']=='PUMaVOS' and row.get('remap255'):
        a=a.copy()
        a[a==255]=row['remap255']
    return a


def inspect(item):
    ds,v,root,extra=item
    row=dict(dataset=ds,video=v,rgb=str(root/'JPEGImages'/v),ann=str(root/'Annotations'/v))
    frames=paths(row)
    annotations={p.stem:p for p in Path(row['ann']).glob('*.png')}
    assert len(frames)>=3 and {p.stem for p in frames}==set(annotations),(ds,v)
    starts={}
    for i,p in enumerate(frames):
        with Image.open(annotations[p.stem]) as im:
            assert im.mode in ('P','L')
            ids=[o for o,n in enumerate(im.histogram()) if n and o and (o!=255 or ds=='PUMaVOS')]
        for obj in ids:
            starts.setdefault(obj,i)
    if 255 in starts:
        new=next(o for o in range(1,255) if o not in starts)
        starts[new]=starts.pop(255)
        row['remap255']=new
    assert starts,(ds,v)
    first=min(starts.values())
    cuts={pct:max(first,len(frames)*pct//100) for pct in ([25,50,75] if extra else [50])}
    eligible={k:t for k,t in cuts.items() if t+1<len(frames)}
    return dict(**row,n=len(frames),starts=starts,first=first,cuts=eligible,extra=extra)


def main():
    split=FROZEN/'split_manifest.json'
    assert digest(split)==PINNED_SPLIT
    fixed=json.loads(split.read_text())['membership']
    mose=[r['video_id'] for r in fixed if r['role']=='internal-test']
    training=json.loads((OUT.parent/'manifest.json').read_text())['videos']
    assert set(mose).isdisjoint(r['video'] for r in training if r['dataset']=='MOSEv2')
    puma=DATA/'PUMaVOS/extracted/PUBLIC_PUMaVOS'
    pools={'MOSEv2':(mose,DATA/'MOSEv2/extracted/train'),'PUMaVOS':([p.name for p in (puma/'JPEGImages').iterdir() if p.is_dir()],puma),'VOST':((VOST/'ImageSets/val.txt').read_text().split(),VOST)}
    items=[]
    for ds,(names,root) in pools.items():
        assert len(names)==len(set(names))=={'MOSEv2':183,'PUMaVOS':24,'VOST':70}[ds]
        sample=sorted(names,key=lambda v:hashlib.sha256(f'{SALT}/{ds}/{v}'.encode()).digest())[:8]
        items.extend((ds,v,root,v in sample) for v in sorted(names))
    with ThreadPoolExecutor(max_workers=10) as pool:
        cases=list(pool.map(inspect,items))
    write_json(OUT/'plan.json',dict(split_sha256=PINNED_SPLIT,protocol=digest(OUT/'프로토콜.md'),cases=cases))
    print(Counter(r['dataset'] for r in cases),flush=True)


if __name__=='__main__':
    main()
