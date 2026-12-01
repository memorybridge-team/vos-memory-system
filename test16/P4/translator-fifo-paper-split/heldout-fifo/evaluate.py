"""Score frozen models and benchmark five complete online pipelines."""
import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

from prepare import OUT, decode, paths
sys.path.insert(0,str(OUT.parent/'sensory-1x1'))
from build_manifest import digest, write_json
from collect import configure
from legacy_models import ROOT,nets
from run import InferenceCore, extract_state, inject_state, rgb, score
from sensory_model import SensoryTranslator
from translator import MemoryTranslator
from validate_all import CHECKPOINTS
from validate_all_baselines import WEIGHT_HASHES

LIVE=('small','base','restart','zero','learned')
ALL=(*LIVE,'mean','shuffle')
SENSORY='5e9a0738fbd21749c4c60d7fc3e595886bd7a1def56af57693c78129bd6d5efb'

def seed(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:15],16)

def load_models():
    for kind in ('small','base'):
        assert digest(ROOT/'weights'/f'cutie-{kind}-mega.pth')==WEIGHT_HASHES[kind]
    kp,kh=CHECKPOINTS['40']
    weights=[]
    for cls,p,h in ((MemoryTranslator,OUT.parent/kp,kh),(SensoryTranslator,OUT.parent/'sensory-1x1/sensory.pt',SENSORY)):
        assert digest(p)==h
        model=cls().cuda().eval()
        model.load_state_dict(torch.load(p,map_location='cuda',weights_only=True)['model'])
        weights.append(model)
    networks=nets()
    for _,cfg in networks:
        cfg.max_internal_size=480
    m=json.loads((OUT/'mean.json').read_text())
    assert m['n']==3383 and len(m['mean'])==256
    return networks,*weights,torch.tensor(m['mean'],device='cuda').reshape(1,256,1,1)

class Case:
    def __init__(self,row,cut):
        self.row=row
        self.paths=paths(row)
        self.cut=cut
        self.first=row['first']
        self.prompts=defaultdict(list)
        for obj,i in row['starts'].items():
            if i<=cut:
                self.prompts[i].append(int(obj))
        self.ids=sorted(o for group in self.prompts.values() for o in group)
        self.labels={}
        for i,ids in self.prompts.items():
            gt=self.truth(i)
            with Image.open(self.paths[i]) as im:
                if (gt.shape[1],gt.shape[0])!=im.size:
                    gt=np.asarray(Image.fromarray(gt).resize(im.size,Image.Resampling.NEAREST))
            self.labels[i]=torch.as_tensor(np.where(np.isin(gt,ids),gt,0),device='cuda',dtype=torch.long)
        assert self.ids and self.first<=cut<len(self.paths)-1

    def truth(self,i):
        return decode(self.row,Path(self.row['ann'])/(self.paths[i].stem+'.png'))

    def prefix(self,net,*,cpu_output=False):
        core=InferenceCore(*net)
        previous=None
        for i in range(self.first,self.cut+1):
            prob=core.step(rgb(self.paths[i]),self.labels.get(i),self.prompts.get(i))
            if i==self.cut or cpu_output:
                hard=core.output_prob_to_mask(prob)
                if i==self.cut:
                    previous=hard
                if cpu_output:
                    hard.to(torch.uint8).cpu()
        return core,previous

    def snapshot(self,core):
        ids=[obj.id for _,obj in sorted(core.object_manager.tmp_id_to_obj.items())]
        assert set(ids)==set(self.ids)
        return extract_state(core,mask_ids=ids,cursor=self.cut-self.first)

    def target(self,method,snap,models):
        networks,kv,sensory,mean=models
        if method=='restart':
            core=InferenceCore(*networks[1])
            core.curr_ti=self.cut-self.first
            return core
        core=inject_state(snap,*networks[1])
        kv.translate_bank(core.memory.work_mem)
        for obj,h in core.memory.sensory.items():
            if method=='zero':
                h.zero_()
            elif method=='mean':
                core.memory.sensory[obj]=mean.expand_as(h).clone()
            else:
                if method=='shuffle':
                    gen=torch.Generator().manual_seed(seed(f"{self.row['dataset']}/{self.row['video']}/{self.cut}/{obj}"))
                    perm=torch.randperm(h.shape[-2]*h.shape[-1],generator=gen).to(h.device)
                    h=h.flatten(2).index_select(2,perm).reshape_as(h)
                assert method in ('learned','shuffle')
                core.memory.sensory[obj]=sensory(h)
        return core

    def step(self,core,frame,i,method,previous):
        restart=method=='restart' and i==self.cut+1
        prob=core.step(frame,previous if restart else None,self.ids if restart else None,end=i==len(self.paths)-1)
        return core.output_prob_to_mask(prob).to(torch.uint8).cpu().numpy()

    def scores(self,i,pred):
        gt=self.truth(i)
        if pred.shape!=gt.shape:
            pred_score=np.asarray(Image.fromarray(pred).resize((gt.shape[1],gt.shape[0]),Image.Resampling.NEAREST))
        else:
            pred_score=pred
        return dict(t=i,present=[o for o in self.ids if np.any(gt==o)],jf=score(pred_score,gt,self.ids),
                    hash=hashlib.sha256(pred.tobytes()).hexdigest())

    def quality(self,models):
        nets_pair=models[0]
        small,previous=self.prefix(nets_pair[0])
        snap=self.snapshot(small)
        results={}
        with ThreadPoolExecutor(max_workers=3) as pool:
            for method in ALL:
                if method=='small':
                    core=small
                    del small
                elif method=='base':
                    core,_=self.prefix(nets_pair[1])
                else:
                    core=self.target(method,snap,models)
                records,queue=[],deque()
                for i in range(self.cut+1,len(self.paths)):
                    pred=self.step(core,rgb(self.paths[i]),i,method,previous)
                    queue.append(pool.submit(self.scores,i,pred))
                    if len(queue)>=5:
                        records.append(queue.popleft().result())
                records.extend(f.result() for f in queue)
                results[method]=records
                del core
        return results

    def benchmark(self,method,models):
        nets_pair=models[0]
        torch.cuda.synchronize()
        initial=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        core,previous=self.prefix(nets_pair[method=='base'],cpu_output=True)
        first_hash=None
        for i in range(self.cut+1,len(self.paths)):
            frame=rgb(self.paths[i])
            if i==self.cut+1:
                torch.cuda.synchronize()
                mark=time.perf_counter()
                if method not in ('small','base'):
                    snap=None if method=='restart' else self.snapshot(core)
                    core=self.target(method,snap,models)
                    del snap
            pred=self.step(core,frame,i,method,previous)
            if i==self.cut+1:
                latency=(time.perf_counter()-mark)*1000
                first_pred=pred
        torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        peak=torch.cuda.max_memory_allocated()
        return dict(seconds=seconds,first_ms=latency,peak_mib=peak/2**20,extra_mib=(peak-initial)/2**20,
                    first_hash=hashlib.sha256(first_pred.tobytes()).hexdigest(),
                    last_hash=hashlib.sha256(pred.tobytes()).hexdigest())

def shard(rows,worker):
    bins=[[],[]]
    counts=[0,0]
    for r in sorted(rows,key=lambda r:(-r['n']*(len(r['cuts'])+2*r['extra']),r['video'])):
        k=counts.index(min(counts))
        bins[k].append(r)
        counts[k]+=r['n']*(len(r['cuts'])+2*r['extra'])
    return sorted(bins[worker],key=lambda r:seed(r['dataset']+r['video']))

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',type=int,choices=(0,1),required=True)
    parser.add_argument('--timing',action='store_true')
    args=parser.parse_args()
    configure()
    cv2.setNumThreads(1)
    models=load_models()
    plan=json.loads((OUT/'plan.json').read_text())
    assert digest(OUT/'프로토콜.md')==plan['protocol']
    sig=dict(plan=digest(OUT/'plan.json'),program=digest(Path(__file__)),mean=digest(OUT/'mean.json'),
             kv=CHECKPOINTS['40'][1],sensory=SENSORY,loader=digest(OUT/'prepare.py'))
    folder=OUT/('timing' if args.timing else 'raw')
    folder.mkdir(exist_ok=True)
    for row in shard(plan['cases'],args.worker):
        if args.timing and not row['extra']:
            continue
        ds,vid=row['dataset'],row['video']
        for pct,cut in row['cuts'].items():
            if args.timing and pct!='50':
                continue
            out=folder/f'{ds}--{vid}--{pct}.json'
            signature=dict(**sig,dataset=ds,video=vid,pct=pct,cut=cut,gpu=os.environ['CUDA_VISIBLE_DEVICES'])
            if out.exists():
                assert json.loads(out.read_text())['signature']==signature
                continue
            c=Case(row,cut)
            if args.timing:
                quality=json.loads((OUT/'raw'/out.name).read_text())
                assert quality['signature']==signature
                trials=defaultdict(list)
                rng=random.Random(seed('bench'+ds+vid))
                order=list(LIVE)
                for rep in range(4):
                    rng.shuffle(order)
                    for method in order:
                        result=c.benchmark(method,models)
                        ref=quality['frames'][method]
                        assert result['first_hash']==ref[0]['hash'] and result['last_hash']==ref[-1]['hash'],(ds,vid,method)
                        if rep:
                            trials[method].append(result)
                write_json(out,dict(signature=signature,trials=trials,n=row['n']-row['first']))
            else:
                write_json(out,dict(signature=signature,ids=c.ids,frames=c.quality(models)))
            print(ds,vid,pct,flush=True)

if __name__=='__main__':
    main()
