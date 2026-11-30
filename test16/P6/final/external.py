"""Evaluate the frozen external cohort. Time one entire stream, then score its saved CPU outputs."""
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from evaluate_fifo import CHECKPOINT, MODEL_DIR
from pipeline import HERE, METHODS, load_rows, predict
from run import mask, save, score_frame
from train import nets, setup
from translator import MemoryTranslator

cv2.setNumThreads(1)
VERSION_FILES = ["external.py","pipeline.py","candidates.json","run.sh"]
VERSION = hashlib.sha256(b"".join((HERE / f).read_bytes() for f in VERSION_FILES)).hexdigest()


def fingerprint(labels):
    return hashlib.sha256(labels.tobytes()).hexdigest()


@torch.inference_mode()
def evaluate(row, networks, model):
    paths = sorted(Path(row["rgb"]).glob("*.jpg"),key=lambda p:int(p.stem))
    ann = Path(row["ann"])
    ids = row["ids"]
    assert len(paths) == row["n"] and max(ids) < 255
    a = mask(ann / (paths[0].stem + ".png"),False)
    a[a == 255] = 0
    assert sorted(i for i in np.unique(a).tolist() if i) == ids
    prompt = torch.from_numpy(a.astype(np.int64)).cuda()
    directory = HERE / "external_raw" / row["dataset"] / row["video"]
    directory.mkdir(exist_ok=True,parents=True)
    native = {}
    jobs = [(0,"small"),(0,"base")]
    switched = [(cut,m) for cut in row["cuts"] for m in METHODS if m not in ("small","base")]
    random.Random("P6external-"+row["video"]).shuffle(switched)
    jobs.extend(switched)
    for m in METHODS:
        predict(paths[:8],row,5,m,networks,model,prompt)
    for cut,method in jobs:
        key = method if not cut else f"t{cut}_{method}"
        dest = directory / (key+".json")
        signature = dict(version=VERSION, checkpoint=CHECKPOINT, video=row["video"], dataset=row["dataset"],
                         cut=cut, method=method,n=len(paths),ids=ids)
        if dest.exists():
            d = json.loads(dest.read_text())
            assert d["signature"] == signature
            if cut == 0:
                native[method] = d["frames"]
            continue
        labels = []
        def capture(i,path,output):
            # Every method delivers a full-resolution host label per supplied RGB.
            value = output.to(torch.uint8).cpu().numpy()
            if i >= (cut + 1 if cut else 0):
                labels.append(value)
        torch.cuda.synchronize()
        initial = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        last, historical = predict(paths,row,cut,method,networks,model,prompt,capture)
        torch.cuda.synchronize()
        seconds = time.perf_counter()-begin
        peak = torch.cuda.max_memory_allocated()
        del last
        start = cut+1 if cut else 0
        assert len(labels)==len(paths)-start
        if method in ("translator","direct","mask_only","small","base"):
            assert historical == 0
        if method == "replay":
            assert historical == cut+1
            frames = native["base"][start:]
            assert len(frames)==len(labels) and all(f["label_hash"]==fingerprint(x) for f,x in zip(frames,labels))
        else:
            def score(item):
                i,label=item
                return score_frame(i,paths[i],ann,ids,label,False)
            with ThreadPoolExecutor(max_workers=6) as pool:
                frames = list(pool.map(score,enumerate(labels,start)))
        del labels
        assert [f["t"] for f in frames] == list(range(start,len(paths)))
        record = dict(signature=signature, seconds=seconds, peak_bytes=peak, extra_peak_bytes=peak-initial,
                      historical_rgb=historical, frames=frames)
        save(dest,record)
        if not cut:
            native[method] = frames
        print(row["dataset"],row["video"],key,flush=True)


def main():
    setup()
    path=MODEL_DIR/"best.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==CHECKPOINT
    state=torch.load(path,map_location="cuda",weights_only=True)
    assert state["epoch"]==36
    model=MemoryTranslator().cuda().eval()
    model.load_state_dict(state["model"])
    networks=nets()
    for _,cfg in networks:
        cfg.max_internal_size=480
    rows = [r for pair in zip(load_rows("lvos"),load_rows("m3vos")) for r in pair]
    assert len(rows)==40
    for row in rows:
        evaluate(row,networks,model)
    print("EXTERNAL_COMPLETE",flush=True)


if __name__=="__main__":
    main()
