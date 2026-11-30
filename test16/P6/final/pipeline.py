"""Time the complete, resident-model video pipeline; optionally collect untimed frame scores."""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from evaluate_fifo import CHECKPOINT, MODEL_DIR
from run import InferenceCore, extract_state, inject_state, mask, rgb, save, score_frame
from train import ROOT, nets, setup
from translator import MemoryTranslator

HERE = Path(__file__).resolve().parent
METHODS = ("small", "base", "replay", "mask", "mask_only", "direct", "translator")
SOURCE = ROOT / "expanded/full2017-external20"
FOLLOW = ROOT / "expanded/memory-benefit"


def predict(paths, row, cut, method, networks, model, prompt, observe=None):
    ids = row["ids"]
    (small, scfg), (base, bcfg) = networks
    core = InferenceCore(base, bcfg) if method == "base" else InferenceCore(small, scfg)
    anchors = {}
    previous = None
    past_rgb_reads = 0
    for i, path in enumerate(paths):
        current = rgb(path)
        if i == cut + 1 and method not in ("small", "base"):
            if method in ("translator", "direct"):
                snap = extract_state(core, mask_ids=ids, cursor=cut)
                core = inject_state(snap, base, bcfg)
                if method == "translator":
                    model.translate_bank(core.memory.work_mem)
            else:
                core = InferenceCore(base, bcfg)
                if method == "mask_only":
                    core.curr_ti = cut
                else:
                    indices = range(cut + 1) if method == "replay" else sorted({0, *(t for t,_ in anchors.values())})
                    hard_masks = {t: labels for t, labels in anchors.values()} if method == "mask" else {}
                    for t in indices:
                        core.curr_ti = t - 1
                        labels = prompt if t == 0 else hard_masks.get(t)
                        core.step(rgb(paths[t]), labels, ids if labels is not None else None)
                        past_rgb_reads += 1
                    core.curr_ti = cut
        supplied = prompt if i == 0 else previous if method == "mask_only" and i == cut + 1 else None
        probs = core.step(current, supplied, ids if supplied is not None else None, end=i==len(paths)-1)
        output = core.output_prob_to_mask(probs)
        if method == "mask" and i <= cut:
            for obj in ids:
                if torch.any(output == obj):
                    anchors[obj] = (i,output)
        if method == "mask_only" and i == cut:
            previous = output
        if observe is not None:
            observe(i, path, output)
    return output, past_rgb_reads


def load_rows(cohort):
    if cohort == "davis":
        return [dict(r, cuts=[5]) for r in json.loads((FOLLOW / "plan.json").read_text())
                if r["dataset"] == "d17-val"]
    return json.loads((HERE / "candidates.json").read_text())[cohort]["cases"]


def prior_last(video, method):
    if method == "translator":
        path = ROOT / "p6-fifo-v1/raw/d17-val" / video / "t5.json"
    else:
        source = FOLLOW if method == "mask_only" else SOURCE
        path = source / "results/d17-val" / video / "t5" / (method + ".json")
    return json.loads(path.read_text())["frames"][-1]["label_hash"]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=("davis","lvos","m3vos"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    assert args.repeats >= 1
    setup()
    path = MODEL_DIR / "best.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == CHECKPOINT
    checkpoint = torch.load(path, weights_only=True, map_location="cuda")
    assert checkpoint["epoch"] == 36
    model = MemoryTranslator().cuda().eval()
    model.load_state_dict(checkpoint["model"])
    networks = nets()
    for _, cfg in networks:
        cfg.max_internal_size = -1 if args.cohort == "davis" else 480
    rows = load_rows(args.cohort)
    assert rows and len({r["video"] for r in rows}) == len(rows)
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for row in rows:
        paths = sorted(Path(row["rgb"]).glob("*.jpg"), key=lambda p:int(p.stem))
        ann = Path(row["ann"])
        assert len(paths) == row["n"]
        a = mask(ann / (paths[0].stem + ".png"),False)
        a[a == 255] = 0
        assert sorted(i for i in np.unique(a).tolist() if i) == row["ids"]
        prompt = torch.from_numpy(a.astype(np.int64)).cuda()
        # Exercise each switching path and decode kernels before timed trials.
        for method in METHODS:
            predict(paths[:8], row, 5, method, networks, model, prompt)
        for cut in row["cuts"]:
            directory = HERE / "raw" / row["dataset"] / row["video"]
            directory.mkdir(exist_ok=True, parents=True)
            dest = directory / f"t{cut}.json"
            signature = dict(checkpoint=CHECKPOINT, code=code_hash, repeats=args.repeats,
                             row=row, cut=cut)
            if dest.exists():
                assert json.loads(dest.read_text())["signature"] == signature
                continue
            outcomes = {m:[] for m in METHODS}
            end_hash = {}
            rng = random.Random(f"P6-final-{row['video']}-{cut}")
            for trial in range(args.repeats):
                order = list(METHODS)
                rng.shuffle(order)
                for method in order:
                    torch.cuda.synchronize()
                    initial = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    pred, reads = predict(paths, row, cut, method, networks, model, prompt)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - start
                    peak = torch.cuda.max_memory_allocated()
                    digest = hashlib.sha256(pred.cpu().numpy().astype(np.int32).tobytes()).hexdigest()
                    del pred
                    assert end_hash.setdefault(method,digest) == digest
                    outcomes[method].append(dict(seconds=seconds, peak_bytes=peak,
                                                 extra_peak_bytes=peak-initial, history_rgb=reads))
            assert end_hash["replay"] == end_hash["base"]
            assert all(r["history_rgb"] == 0 for r in outcomes["translator"])
            result = dict(signature=signature, measurements=outcomes, end_hash=end_hash,
                          device=torch.cuda.get_device_name(), gpu=os.environ["CUDA_VISIBLE_DEVICES"])
            if args.cohort == "davis":
                result["matched_previous_last"] = {m:end_hash[m]==prior_last(row["video"],m) for m in METHODS}
            else:
                # A separate untimed pass stores ground-truth scores after each prediction.
                result["frames"] = {}
                for method in METHODS:
                    frames = []
                    def observe(i, path, pred):
                        frames.append(score_frame(i,path,ann,row["ids"],pred.cpu().numpy().astype(np.int32),False))
                    predict(paths, row, cut, method, networks, model, prompt, observe)
                    assert frames[-1]["label_hash"] == end_hash[method]
                    result["frames"][method] = frames
                assert [f["label_hash"] for f in result["frames"]["base"][cut+1:]] == [
                    f["label_hash"] for f in result["frames"]["replay"][cut+1:]]
            save(dest,result)
            print(row["dataset"],row["video"],cut,flush=True)


if __name__ == "__main__":
    main()
