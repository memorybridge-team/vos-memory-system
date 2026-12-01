"""Switch from Small once; Base has never seen the video before that handoff."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from collect_sensory import OUT
from build_manifest import HERE, digest, frame_paths, write_json
from collect import configure, work_order
from legacy_models import ROOT, nets
from run import InferenceCore, extract_state, inject_state, mask, rgb
from sensory_model import SensoryTranslator
from translator import MemoryTranslator
from validate_all import CHECKPOINTS, PLAN, score_pair
from validate_all_baselines import EXPECTED_PLAN, WEIGHT_HASHES

METHODS = ("copy", "zero", "learned")


@torch.inference_mode()
def evaluate(row, networks, kv, sensory):
    (small,scfg),(base,bcfg) = networks
    source = InferenceCore(small,scfg)
    paths = frame_paths(Path(row["rgb"]), "jpg")
    assert len(paths)==row["n"]
    ann = Path(row["ann"])
    starts = {int(t):ids for t,ids in row["prompts"].items()}
    ends = {int(o):t for o,t in row["score_end"].items()}
    first,cut,last = (row[key] for key in ("first","cut","last"))
    scoring = set(row["scoring_frames"])
    branches,records,pending = {},[],deque()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(first,last+1):
            if i==cut+1:
                ids = [obj.id for _,obj in sorted(source.object_manager.tmp_id_to_obj.items())]
                assert set(ends).issubset(ids)
                snapshot = extract_state(source,mask_ids=ids,cursor=cut-first)
                for method in METHODS:
                    core = inject_state(snapshot,base,bcfg)
                    kv.translate_bank(core.memory.work_mem)
                    if method=="learned":
                        sensory.translate_state(core.memory)
                    elif method=="zero":
                        for hidden in core.memory.sensory.values():
                            hidden.zero_()
                    branches[method]=core
                del source,snapshot
            frame = rgb(paths[i])
            ids = starts.get(i)
            prompt = None
            if ids:
                gt = mask(ann/(paths[i].stem+".png"),False)
                prompt = torch.as_tensor(np.where(np.isin(gt,ids),gt,0),dtype=torch.long,device="cuda")
            if i<=cut:
                source.step(frame,prompt,ids)
                continue
            preds = {}
            for method,core in branches.items():
                prob = core.step(frame,prompt,ids,end=i==last)
                if i in scoring:
                    preds[method]=core.output_prob_to_mask(prob).to(torch.uint8).cpu().numpy()
            if i in scoring:
                eligible = [obj for obj,end in ends.items() if i<=end]
                pending.append(pool.submit(score_pair,i,paths[i],ann,eligible,preds))
                if len(pending)>=8:
                    records.append(pending.popleft().result())
        records.extend(p.result() for p in pending)
    assert [f["t"] for f in records]==row["scoring_frames"] and records[0]["t"]==cut+1
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",type=int,choices=(0,1),required=True)
    args = parser.parse_args()
    configure()
    cv2.setNumThreads(1)
    assert digest(PLAN)==EXPECTED_PLAN
    for size in ("small","base"):
        assert digest(ROOT/"weights"/f"cutie-{size}-mega.pth")==WEIGHT_HASHES[size]
    kv_path,expected=CHECKPOINTS["40"]
    assert digest(HERE/kv_path)==expected
    kv=MemoryTranslator().cuda().eval()
    kv.load_state_dict(torch.load(HERE/kv_path,map_location="cuda",weights_only=True)["model"])
    checkpoint=OUT/"sensory.pt"
    trained=json.loads((OUT/"training.json").read_text())
    assert digest(checkpoint)==trained["checkpoint_sha256"]
    state=torch.load(checkpoint,map_location="cuda",weights_only=True)
    assert state["signature"]==trained["signature"]
    sensory=SensoryTranslator().cuda().eval()
    sensory.load_state_dict(state["model"])
    nets_pair=nets()
    for _,cfg in nets_pair:
        cfg.max_internal_size=480
    rows=json.loads(PLAN.read_text())["cases"]
    folder=OUT/"raw"
    folder.mkdir(exist_ok=True)
    sig=dict(plan=EXPECTED_PLAN,program=digest(Path(__file__)),kv=expected,
             sensory=trained["checkpoint_sha256"],module=digest(OUT/"sensory_model.py"))
    for i,row in enumerate(work_order(rows,2)[args.worker],1):
        ds,vid=row["dataset"],row["video"]
        path=folder/(ds+"-"+vid+".json")
        signature=dict(**sig,dataset=ds,video=vid)
        if path.exists():
            assert json.loads(path.read_text())["signature"]==signature
            continue
        frames=evaluate(row,nets_pair,kv,sensory)
        write_json(path,dict(signature=signature,frames=frames))
        print(i,ds,vid,len(frames),flush=True)


if __name__=="__main__":
    main()
