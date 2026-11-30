"""Paired replay-free Cutie continuation, using the first arriving RGB as an anchor."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image

from run import InferenceCore, extract_state, inject_state, load_model, mask, rgb, save, score_frame, timed

ROOT = Path("/workspace/cutie-p3-20261129")
PREV = ROOT/"expanded/full2017-external20"
OUT = ROOT/"expanded/memory-benefit"
EXT = Path("/workspace/j700qtcgrg/CMMT/data")
DATA = {"d17-val": PREV/"assets/davis2017", "d17-train": PREV/"assets/davis2017",
        "lvos": EXT/"LVOSv2/extracted/valid", "m3vos": EXT/"M3VOS-manual/data"}
METHODS = ("mask_only", "direct", "replay", "kv", "address_only", "values_only", "anchor_repeat", "kv_sensory")


def make_plan():
    # Offline event labels select windows only. No annotated suffix is passed to a core.
    plan = []
    for ds, root in DATA.items():
        for v in (PREV/f"manifests/{ds}.txt").read_text().split():
            scale = "480p" if ds.startswith("d17") else ""
            frames = sorted((root/"JPEGImages"/scale/v).glob("*.jpg"), key=lambda p:int(p.stem))
            ann = root/"Annotations"/scale/v
            ids = [int(i) for i in np.unique(mask(ann/(frames[0].stem+".png"),False)) if i not in (0,255)]
            cuts = {4,5,len(frames)//2}
            absent = dict.fromkeys(ids,0)
            events = []
            for t,p in enumerate(frames):
                with Image.open(ann/(p.stem+".png")) as im:
                    present = set(np.unique(np.asarray(im)).tolist())
                for i in ids:
                    if i in present:
                        gap = absent[i]
                        cut = t-gap-1
                        if gap >= 3 and cut >= 5 and t+4 < len(frames):
                            events.append(dict(cut=cut, object=i, returns=t))
                        absent[i]=0
                    else:
                        absent[i]+=1
                if events:
                    break
            if events:
                cuts.add(events[0]["cut"])
            plan.append(dict(dataset=ds,video=v,ids=ids,n=len(frames),cuts=sorted(cuts),
                             event=events[0] if events else None,rgb=str(frames[0].parent),ann=str(ann)))
    return plan


def extend(anchor, source, method):
    dst, src = anchor.memory.work_mem, source.memory.work_mem
    if dst.buckets != src.buckets or anchor.memory.HW != source.memory.HW:
        raise ValueError("Inconsistent object order or grid")
    for bucket, ids in src.buckets.items():
        tile = dst.k[bucket].shape[-1]
        count = min(src.k[bucket].shape[-1]//tile, anchor.memory.max_mem_frames)
        if count < 1 or src.k[bucket].shape[-1] % tile:
            raise ValueError("Expected aligned FIFO frame grids")
        def features(target, historical, use_history):
            if use_history:
                return historical[..., -tile*count:]
            return target.repeat(1,1,count)
        use_keys = method in ("kv","kv_sensory","address_only")
        use_values = method in ("kv","kv_sensory","values_only")
        keys = features(dst.k[bucket],src.k[bucket],use_keys)
        shrink = features(dst.s[bucket],src.s[bucket],use_keys)
        values = {i:features(dst.v[i],src.v[i],use_values) for i in ids}
        dst.add(keys,values,shrink,None,supposed_bucket_id=bucket,as_permanent="no")
        assert dst.non_perm_size(bucket) == tile*count
    if method == "kv_sensory":
        anchor.memory.sensory = {i:x.clone() for i,x in source.memory.sensory.items()}


def one(row, cut, nets, cfgs):
    folder=OUT/"results"/row["dataset"]/row["video"]/f"t{cut}"
    folder.mkdir(parents=True,exist_ok=True)
    if all((folder/(m+".json")).exists() for m in METHODS):
        return
    paths=sorted(Path(row["rgb"]).glob("*.jpg"),key=lambda p:int(p.stem))
    ann,ids=Path(row["ann"]),row["ids"]
    a=mask(ann/(paths[0].stem+".png"),False)
    a[a==255]=0
    prompt=torch.from_numpy(a.astype(np.int64)).cuda()
    def run_prefix(size):
        core=InferenceCore(nets[size],cfgs[size])
        for t in range(cut+1):
            prob=core.step(rgb(paths[t]),prompt if t==0 else None,ids if t==0 else None)
        return core,core.output_prob_to_mask(prob)
    source,hard=run_prefix("small")
    frame=rgb(paths[cut+1])
    def first(method):
        if method=="replay":
            core,_=run_prefix("base")
            pred=core.output_prob_to_mask(core.step(frame))
        elif method=="direct":
            snap=extract_state(source,mask_ids=ids,cursor=cut)
            core=inject_state(snap,nets["base"],cfgs["base"])
            pred=core.output_prob_to_mask(core.step(frame))
        else:
            core=InferenceCore(nets["base"],cfgs["base"])
            core.curr_ti=cut
            pred=core.output_prob_to_mask(core.step(frame,hard,ids))
            if method!="mask_only":
                extend(core,source,method)
        return core,pred
    for method in METHODS:
        dest=folder/(method+".json")
        if dest.exists():
            continue
        (core,pred),cost=timed(lambda:first(method))
        result=[]
        for t in range(cut+1,len(paths)):
            if t>cut+1:
                pred=core.output_prob_to_mask(core.step(rgb(paths[t]),end=t==len(paths)-1))
            result.append(score_frame(t,paths[t],ann,ids,pred.cpu().numpy().astype(np.int32),False))
        save(dest,dict(method=method,cut=cut,through_first_ms=cost["ms"],frames=result,
                       gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"]))
        del core
        print(row["dataset"],row["video"],cut,method,flush=True)


@torch.inference_mode()
def main():
    if os.environ["CUDA_VISIBLE_DEVICES"]!="GPU-0c560aa0-beab-2263-ebfa-6afec4e80208" or torch.cuda.device_count()!=1:
        raise RuntimeError("Physical GPU0 required")
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    manifest=OUT/"plan.json"
    if not manifest.exists():
        save(manifest,make_plan())
    plan=json.loads(manifest.read_text())
    assert len(plan)==130 and len({(r["dataset"],r["video"]) for r in plan})==130
    args=SimpleNamespace(config=ROOT/"upstream/cutie/config",weights=ROOT/"weights")
    nets,cfgs={},{}
    for size in ("small","base"):
        nets[size],cfgs[size]=load_model(size,args)
    for row in plan:
        for cfg in cfgs.values():
            cfg.max_internal_size=480 if row["dataset"] in ("lvos","m3vos") else -1
        for cut in row["cuts"]:
            one(row,cut,nets,cfgs)


if __name__=="__main__":
    main()
