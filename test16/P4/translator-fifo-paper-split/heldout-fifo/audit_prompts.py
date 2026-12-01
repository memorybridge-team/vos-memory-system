"""Check prompt ID survival through annotation and Cutie internal resolution changes."""
from collections import defaultdict,Counter
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from prepare import OUT,decode,paths
from build_manifest import write_json

def main():
    rows=json.loads((OUT/'plan.json').read_text())['cases']
    counts=defaultdict(Counter); geometry={};missing=[]
    for r in rows:
        frames=paths(r)
        reg=defaultdict(list)
        for obj,t in r['starts'].items():
            reg[t].append(int(obj))
        ds,vid=r['dataset'],r['video']
        for t,ids in reg.items():
            p=frames[t]
            a=decode(r,Path(r['ann'])/(p.stem+'.png'))
            with Image.open(p) as im:
                w,h=im.size
            if (a.shape[1],a.shape[0])!=(w,h):
                geometry[ds+'/'+vid]=[list(a.shape),[h,w]]
                a=np.asarray(Image.fromarray(a).resize((w,h),Image.Resampling.NEAREST))
            label=torch.from_numpy(np.where(np.isin(a,ids),a,0).astype(np.float32))
            short=min(h,w)
            if short>480:
                label=F.interpolate(label[None,None],size=(int(h/short*480),int(w/short*480)),mode='nearest-exact')[0,0]
            present=set(torch.unique(label).tolist())
            for o in ids:
                if o not in present:
                    missing.append([ds,vid,t,o])
            counts[ds].update(prompt_frames=1,objects=len(ids))
    write_json(OUT/'prompt_audit.json',dict(counts=dict(counts),geometry=geometry,missing=missing))

if __name__=='__main__':
    main()
