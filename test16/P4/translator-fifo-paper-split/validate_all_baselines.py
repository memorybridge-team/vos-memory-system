"""Run native Cutie Small/Base and DAVIS v1 on the frozen 306-video plan."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from run import InferenceCore, extract_state, inject_state, mask, rgb

from build_manifest import HERE, digest, frame_paths, write_json
from collect import work_order
from fit import load_old
from legacy_models import ROOT, nets
from validate_all import OUTPUT, PLAN, score_pair

PROGRAM = Path(__file__).resolve()
BASELINES = OUTPUT / "baselines"
WEIGHT_HASHES = {
    "small": "f8b52a9c68e7d84f26d52eb771613ad36f7c6ac46a193e093e12ca39f27dd48f",
    "base": "9c05402ee36d3a356fb72715d263ba7e1ea06ad3bada48c1306491792da43023",
    "davis_v1": "15a1a4b9a19282230fce81402436ee92a48968b72f155ac4a5aff9a31bdb3b8a",
}
METHODS = tuple(WEIGHT_HASHES)
EXPECTED_PLAN = "9646e5f7302730f311bb12ba800ba54e545022bfd6d17f0f6a7d8281344cb2df"


def signature(row):
    return dict(version=digest(PROGRAM), plan=EXPECTED_PLAN, weights=WEIGHT_HASHES,
                dataset=row["dataset"], video=row["video"])


@torch.inference_mode()
def evaluate(row, networks, translator):
    (small, scfg),(base, bcfg) = networks
    paths = frame_paths(Path(row["rgb"]), "jpg")
    assert len(paths) == row["n"]
    ann = Path(row["ann"])
    starts = {int(k): v for k,v in row["prompts"].items()}
    ends = {int(obj):end for obj,end in row["score_end"].items()}
    first, cut, last = (row[k] for k in ("first","cut","last"))
    scoring = set(row["scoring_frames"])
    cores = {"small": InferenceCore(small, scfg), "base": InferenceCore(base, bcfg)}
    results = []
    pending = deque()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(first, last+1):
            if i == cut+1:
                source = cores["small"]
                ids = [obj.id for _, obj in sorted(source.object_manager.tmp_id_to_obj.items())]
                assert set(ends).issubset(ids)
                snap = extract_state(source, mask_ids=ids, cursor=cut-first)
                target = inject_state(snap, base, bcfg)
                translator.translate_bank(target.memory.work_mem)
                cores["davis_v1"] = target
                del snap
            path = paths[i]
            frame = rgb(path)
            ids = starts.get(i)
            prompt = None
            if ids:
                gt = mask(ann / (path.stem + ".png"), False)
                prompt = torch.as_tensor(np.where(np.isin(gt, ids), gt, 0), dtype=torch.long, device="cuda")
            predictions = {}
            for method,core in cores.items():
                prob = core.step(frame, prompt, ids, end=i==last)
                if i in scoring:
                    predictions[method] = core.output_prob_to_mask(prob).to(torch.uint8).cpu().numpy()
            if i in scoring:
                assert set(predictions) == set(METHODS)
                required = [obj for obj,end in ends.items() if i <= end]
                pending.append(pool.submit(score_pair, i, path, ann, required, predictions))
                if len(pending) >= 8:
                    results.append(pending.popleft().result())
        results.extend(x.result() for x in pending)
    assert [x["t"] for x in results] == row["scoring_frames"]
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, choices=(0,1), required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1
    assert digest(PLAN) == EXPECTED_PLAN
    for size in ("small","base"):
        assert digest(ROOT / "weights" / f"cutie-{size}-mega.pth") == WEIGHT_HASHES[size]
    assert digest(HERE.parent / "translator-fifo-v1/best.pt") == WEIGHT_HASHES["davis_v1"]
    cv2.setNumThreads(1)
    torch.manual_seed(7)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = json.loads(PLAN.read_text())["cases"]
    assert len(rows) == 306
    if args.smoke:
        rows = [r for r in rows if r["video"] in ("d83wYdy0","8xl2rojx")]
    translator = load_old(torch.device("cuda"))
    networks = nets()
    for _,cfg in networks:
        cfg.max_internal_size = 480
    todo = work_order(rows, 2)[args.worker]
    folder = BASELINES / ("smoke" if args.smoke else "raw")
    folder.mkdir(exist_ok=True, parents=True)
    for i,row in enumerate(todo,1):
        v,ds = row["video"],row["dataset"]
        out = folder / f"{ds}-{v}.json"
        sig = signature(row)
        if out.exists():
            assert json.loads(out.read_text())["signature"] == sig
            continue
        begin = time.monotonic()
        frames = evaluate(row, networks, translator)
        write_json(out, dict(signature=sig, frames=frames))
        print(json.dumps(dict(worker=args.worker, videos=i, total=len(todo), dataset=ds, video=v,
                              frames=len(frames), seconds=round(time.monotonic()-begin,2))), flush=True)


if __name__ == "__main__":
    main()
