"""Track four controlled cut-time interventions through the full MOSEv2 suffix."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from run import InferenceCore, extract_state, inject_state, mask, rgb
from build_manifest import HERE, digest, frame_paths, write_json
from collect import configure, work_order
from diagnose_mose import OUT, SWAPS, copy_fields
from legacy_models import ROOT, nets
from translator import MemoryTranslator
from validate_all import CHECKPOINTS, PLAN, score_pair
from validate_all_baselines import EXPECTED_PLAN, WEIGHT_HASHES

METHODS = ("native_kv", "native_aux", "native_value", "native_sensory")


@torch.inference_mode()
def evaluate(row, networks, model):
    (small, scfg), (base, bcfg) = networks
    source, native = InferenceCore(small, scfg), InferenceCore(base, bcfg)
    paths = frame_paths(Path(row["rgb"]), "jpg")
    ann = Path(row["ann"])
    cut, last = row["cut"], row["last"]
    ids = list(map(int, row["score_end"]))
    assert row["first"] == 0 and row["prompts"] == {"0": ids}
    assert all(i == last for i in row["score_end"].values())
    for i in range(cut+1):
        frame = rgb(paths[i])
        prompt = None
        if i == 0:
            labels = mask(ann / (paths[0].stem + ".png"), False)
            prompt = torch.as_tensor(np.where(np.isin(labels, ids), labels, 0), dtype=torch.long, device="cuda")
        source.step(frame, prompt, ids if i == 0 else None)
        native.step(frame, prompt, ids if i == 0 else None)
    live_ids = [obj.id for _, obj in sorted(source.object_manager.tmp_id_to_obj.items())]
    assert set(live_ids) == set(ids)
    assert native.curr_ti == source.curr_ti == cut and native.last_mem_ti == source.last_mem_ti
    a, b = source.memory.work_mem, native.memory.work_mem
    assert a.buckets == b.buckets and dict(a.perm_end_pt) == dict(b.perm_end_pt)
    snapshot = extract_state(source, mask_ids=live_ids, cursor=cut)
    branches = {}
    for name in METHODS:
        core = inject_state(snapshot, base, bcfg)
        model.translate_bank(core.memory.work_mem)
        copy_fields(core, native, SWAPS[name])
        branches[name] = core
    del source, native, snapshot, a, b
    scoring = set(row["scoring_frames"])
    frames, pending = [], deque()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(cut+1, last+1):
            frame, pred = rgb(paths[i]), {}
            for name, core in branches.items():
                prob = core.step(frame, end=i == last)
                if i in scoring:
                    pred[name] = core.output_prob_to_mask(prob).to(torch.uint8).cpu().numpy()
            if i in scoring:
                pending.append(pool.submit(score_pair, i, paths[i], ann, ids, pred))
                if len(pending) >= 8:
                    frames.append(pending.popleft().result())
        frames.extend(job.result() for job in pending)
    assert [f["t"] for f in frames] == row["scoring_frames"]
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=int, choices=(0, 1))
    args = parser.parse_args()
    configure()
    cv2.setNumThreads(1)
    assert digest(PLAN) == EXPECTED_PLAN
    for size in ("small", "base"):
        assert digest(ROOT / "weights" / f"cutie-{size}-mega.pth") == WEIGHT_HASHES[size]
    path, sha = CHECKPOINTS["40"]
    assert digest(HERE / path) == sha
    model = MemoryTranslator().cuda().eval()
    model.load_state_dict(torch.load(HERE / path, map_location="cuda", weights_only=True)["model"])
    networks = nets()
    for _, cfg in networks:
        cfg.max_internal_size = 480
    rows = [r for r in json.loads(PLAN.read_text())["cases"] if r["dataset"] == "MOSEv2"]
    assert len(rows) == 166
    folder = OUT / "suffix"
    folder.mkdir(exist_ok=True, parents=True)
    script = digest(Path(__file__))
    for i, row in enumerate(work_order(rows, 2)[args.worker], 1):
        video = row["video"]
        signature = dict(video=video, plan=EXPECTED_PLAN, program=script,
                         substitutions=digest(HERE / "diagnose_mose.py"), epoch40=sha)
        out = folder / (video + ".json")
        if out.exists():
            assert json.loads(out.read_text())["signature"] == signature
            continue
        frames = evaluate(row, networks, model)
        first = json.loads((OUT / "raw" / (video + ".json")).read_text())["frame"]
        assert all(first["label_hash"][k] == frames[0]["label_hash"][k] for k in METHODS)
        write_json(out, dict(signature=signature, frames=frames))
        print(i, video, flush=True)


if __name__ == "__main__":
    main()
