import hashlib
import json
import os
import statistics
from pathlib import Path
import numpy as np
import torch
import unseen_eval as ev
from jf_eval import assemble, Sources
from sam2.build_sam import build_sam2_video_predictor

assert torch.cuda.device_count()==1
root=Path(os.environ['REVIEW_ROOT'])
manifest=json.loads((root/'cohorts.json').read_text())['paper-puma']['cases']
assert len(manifest)==26 and len({e['video'] for e in manifest})==24
metrics,reason=ev.load_official_metrics()
if metrics is None: raise RuntimeError(reason)
def build():
    return build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_l.yaml',str(ev.CHECKPOINTS/'sam2.1_hiera_large.pt'),device='cuda')
original,receiver=build(),build()
sources=Sources(torch.device('cuda'))
native={}
score=ev.score
def record(video,frame,mask,obj,metrics):
    native[frame]=hashlib.sha256(np.packbits(mask).tobytes()).digest()
    return score(video,frame,mask,obj,metrics)
out=Path('cases')
out.mkdir(exist_ok=True)
rows=[]
for e in manifest:
    name,obj,start,end=(e[k] for k in ('video','object','start','end'))
    path=out/f'{name}_{obj}.json'
    if path.exists():
        rows.append(json.loads(path.read_text()))
        continue
    video=ev.Video('pumavos',name)
    native.clear()
    ev.score=record
    scores,states,_=ev.rollout(original,video,obj,start,end,set(e['switches'].values()),metrics)
    ev.score=score
    result={}
    for key,sw in e['switches'].items():
        s=states[sw]
        with torch.inference_mode(),torch.autocast('cuda',enabled=False):
            canonical=assemble('self',('direct',)*4,sources,s,s)
        matches=[]
        def check(_,state,frame,mask):
            matches.append(native[frame]==hashlib.sha256(np.packbits(mask).tobytes()).digest())
        resumed=ev.continuations(receiver,video,[('self',canonical,[])],sw,obj,end,metrics,after=check)['self']
        frames=range(sw+1,end+1)
        a,b=ev.summarize(scores,frames),ev.summarize(resumed,frames)
        assert a['n']==b['n']>0 and len(matches)==len(frames)
        result[key]=dict(native=a,reinject=b,identical=sum(matches),frames=len(matches))
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result));tmp.replace(path)
    rows.append(result)
    print(len(rows),name,obj,flush=True)
summary={}
for k in ('25','50','75'):
    summary[k]={m:statistics.mean(r[k][m]['JF'] for r in rows)*100 for m in ('native','reinject')}
    summary[k].update({m:sum(r[k][m] for r in rows) for m in ('identical','frames')})
Path('summary.json').write_text(json.dumps(summary,indent=2))
print(summary,flush=True)
