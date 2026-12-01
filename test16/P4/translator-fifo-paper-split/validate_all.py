"""Compare the epoch-40 and epoch-64 checkpoints on all 306 development videos."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from run import InferenceCore, extract_state, inject_state, mask, rgb, score

from build_manifest import HERE, digest, frame_paths, write_json
from collect import work_order
from legacy_models import nets
from translator import MemoryTranslator

OUTPUT = HERE / "full_validation"
PROGRAM = Path(__file__).resolve()
PLAN = OUTPUT / "plan.json"
CHECKPOINTS = {
    "40": ("best.pt", "471c3f9bc8de1f4f44e1e0611633fda9cdec755b4fa186b014d8ea411c2b087d"),
    "64": ("continuation/best.pt", "f5bfa54cb387125fb086f8b3097ae596866b0b1c346b19b5893675e9e8b5d2a8"),
}


def prepare():
    manifest = HERE / "manifest.json"
    rows = [r for r in json.loads(manifest.read_text())["videos"] if r["role"] == "validation"]
    lv_root = Path(next(r["rgb"] for r in rows if r["dataset"] == "LVOSv2")).parent.parent
    meta = json.loads((lv_root / "val_meta.json").read_text())["videos"]
    result = []
    for row in rows:
        rgbs = frame_paths(Path(row["rgb"]), "jpg")
        truth = {p.stem for p in Path(row["ann"]).glob("*.png")}
        assert len(rgbs) == row["n"]
        times = [int(p.stem) for p in rgbs]
        annotations = [i for i, p in enumerate(rgbs) if p.stem in truth]
        start = {obj: int(i) for i, ids in row["prompts"].items() for obj in ids}
        assert all(rgbs[i].stem in truth for i in start.values())
        if row["dataset"] == "LVOSv2":
            objects = meta[row["video"]]["objects"]
            end = {obj: times.index(int(objects[str(obj)]["frame_range"]["end"])) for obj in start}
        else:
            end = dict.fromkeys(start, len(rgbs)-1)
        requested_cut = len(rgbs)//2
        cut = max(requested_cut, row["first"])
        eligible = {obj: stop for obj, stop in end.items()
                    if start[obj] <= cut and any(cut < i <= stop for i in annotations)}
        # An earlier cut can retain an object with an annotated future coverage window.
        if not eligible:
            possible = [(i, obj, stop) for obj, stop in end.items()
                        for i in (min(cut, stop-1),) if start[obj] <= i
                        and any(i < t <= stop for t in annotations)]
            assert possible, (row["video"], cut, start, end)
            cut = max(item[0] for item in possible)
            eligible = {obj: stop for obj, stop in end.items()
                        if start[obj] <= cut and any(cut < i <= stop for i in annotations)}
        scoring = [i for i in annotations if cut < i <= max(eligible.values())]
        result.append(dict(dataset=row["dataset"], video=row["video"], n=len(rgbs),
                           rgb=row["rgb"], ann=row["ann"], first=row["first"], last=scoring[-1],
                           prompts=row["prompts"], requested_cut=requested_cut, cut=cut,
                           score_end={str(obj): i for obj,i in sorted(eligible.items())},
                           scoring_frames=scoring, annotated_frames=len(annotations)))
    expected = {"MOSEv2":166,"LVOSv2":140}
    assert Counter(r["dataset"] for r in result) == expected
    OUTPUT.mkdir(exist_ok=True)
    write_json(PLAN, dict(manifest_sha256=digest(manifest), checkpoints={k:v[1] for k,v in CHECKPOINTS.items()},
                          cases=result))
    for ds in expected:
        chosen = [r for r in result if r["dataset"] == ds]
        print(ds, len(chosen), sum(len(r["score_end"]) for r in chosen),
              sum(len(r["scoring_frames"]) for r in chosen),
              sum((r["cut"]-r["first"]+1)+2*(r["last"]-r["cut"]) for r in chosen), flush=True)
    print("adjustments", [(r["video"],r["requested_cut"],r["cut"]) for r in result if r["requested_cut"] != r["cut"]], flush=True)


def score_pair(index, path, ann, ids, predictions):
    gt = mask(ann / (path.stem + ".png"), False)
    assert all(x.shape == gt.shape for x in predictions.values())
    return dict(t=index, frame=path.stem, present=[i for i in ids if np.any(gt == i)],
                scores={k:score(x, gt, ids) for k,x in predictions.items()},
                label_hash={k:hashlib.sha256(x.tobytes()).hexdigest() for k,x in predictions.items()})


@torch.inference_mode()
def evaluate(row, networks, models):
    small, scfg = networks[0]
    base, bcfg = networks[1]
    paths = frame_paths(Path(row["rgb"]), "jpg")
    assert len(paths) == row["n"]
    ann = Path(row["ann"])
    starts = {int(k):v for k,v in row["prompts"].items()}
    ends = {int(obj):end for obj,end in row["score_end"].items()}
    first, cut, last = (row[k] for k in ("first","cut","last"))
    scoring = set(row["scoring_frames"])
    source = InferenceCore(small, scfg)
    branches = {}
    records = []
    pending = deque()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(first, last+1):
            if i == cut + 1:
                live_ids = [obj.id for _, obj in sorted(source.object_manager.tmp_id_to_obj.items())]
                assert set(ends).issubset(live_ids)
                snapshot = extract_state(source, mask_ids=live_ids, cursor=cut-first)
                for k,m in models.items():
                    core = inject_state(snapshot, base, bcfg)
                    m.translate_bank(core.memory.work_mem)
                    branches[k] = core
                del snapshot, source
            frame = rgb(paths[i])
            ids = starts.get(i)
            prompt = None
            if ids:
                gt = mask(ann / (paths[i].stem + ".png"), False)
                prompt = torch.as_tensor(np.where(np.isin(gt,ids), gt, 0), dtype=torch.long, device="cuda")
            if i <= cut:
                source.step(frame, prompt, ids)
                continue
            predictions = {}
            for k,core in branches.items():
                prob = core.step(frame, prompt, ids, end=i==last)
                if i in scoring:
                    predictions[k] = core.output_prob_to_mask(prob).to(torch.uint8).cpu().numpy()
            if i in scoring:
                required = [obj for obj, end in ends.items() if i <= end]
                pending.append(pool.submit(score_pair, i, paths[i], ann, required, predictions))
                if len(pending) >= 8:
                    records.append(pending.popleft().result())
        records.extend(task.result() for task in pending)
    assert [r["t"] for r in records] == row["scoring_frames"]
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--worker", type=int, choices=(0,1))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
        return
    assert args.worker is not None and torch.cuda.device_count() == 1
    cv2.setNumThreads(1)
    torch.manual_seed(7)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    plan = json.loads(PLAN.read_text())
    rows = plan["cases"]
    if args.smoke:
        shifted = next(r for r in rows if r["cut"] != r["requested_cut"])
        pilot = next(r for r in rows if r["video"] == "8xl2rojx")
        rows = [shifted,pilot]
    version = digest(PROGRAM)
    plan_sha = digest(PLAN)
    folder = OUTPUT / ("smoke" if args.smoke else "raw")
    folder.mkdir(exist_ok=True)
    models = {}
    for epoch,(file,expected) in CHECKPOINTS.items():
        path = HERE / file
        assert digest(path) == expected
        saved = torch.load(path, map_location="cuda", weights_only=True)
        assert saved["epoch"] == int(epoch)
        models[epoch] = MemoryTranslator().cuda().eval()
        models[epoch].load_state_dict(saved["model"])
    networks = nets()
    for _,cfg in networks:
        cfg.max_internal_size = 480
    todo = work_order(rows,2)[args.worker]
    for i,row in enumerate(todo,1):
        video = row["video"]
        signature = dict(version=version, plan=plan_sha, dataset=row["dataset"], video=video)
        out = folder / (row["dataset"]+"-"+video+".json")
        if out.exists():
            assert json.loads(out.read_text())["signature"] == signature
            continue
        begin = time.monotonic()
        records = evaluate(row,networks,models)
        write_json(out, dict(signature=signature, frames=records))
        print(json.dumps(dict(worker=args.worker, videos=i, total=len(todo), video=video,
                              dataset=row["dataset"], frames=len(records), seconds=round(time.monotonic()-begin,2))),
              flush=True)


if __name__ == "__main__":
    main()
