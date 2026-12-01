"""Test one deployable control: zero the Small sensory state once at the cut."""
import argparse
import json
from pathlib import Path

import cv2
import torch

from build_manifest import HERE, digest, write_json
from collect import configure, work_order
from diagnose_mose import OUT
from legacy_models import ROOT, nets
from translator import MemoryTranslator
from validate_all import CHECKPOINTS, PLAN
from validate_all_baselines import EXPECTED_PLAN, WEIGHT_HASHES
from run import InferenceCore, extract_state, inject_state, mask, rgb
from build_manifest import frame_paths
from validate_all import score_pair
import numpy as np


@torch.inference_mode()
def evaluate(row, networks, model):
    (small, scfg), (base, bcfg) = networks
    paths = frame_paths(Path(row["rgb"]), "jpg")
    ann = Path(row["ann"])
    source = InferenceCore(small, scfg)
    cut, last = row["cut"], row["last"]
    ids = list(map(int, row["score_end"]))
    assert row["first"] == 0 and row["prompts"] == {"0":ids}
    assert all(i == last for i in row["score_end"].values())
    labels = mask(ann / (paths[0].stem + ".png"), False)
    prompt = torch.as_tensor(np.where(np.isin(labels,ids), labels, 0), dtype=torch.long, device="cuda")
    for i in range(cut+1):
        source.step(rgb(paths[i]), prompt if i == 0 else None, ids if i == 0 else None)
    live = [obj.id for _, obj in sorted(source.object_manager.tmp_id_to_obj.items())]
    snap = extract_state(source, mask_ids=live, cursor=cut)
    target = inject_state(snap, base, bcfg)
    model.translate_bank(target.memory.work_mem)
    for hidden in target.memory.sensory.values():
        hidden.zero_()
    del source, snap
    frames = []
    scoring = set(row["scoring_frames"])
    for i in range(cut+1, last+1):
        prob = target.step(rgb(paths[i]), end=i==last)
        if i in scoring:
            pred = target.output_prob_to_mask(prob).to(torch.uint8).cpu().numpy()
            frames.append(score_pair(i, paths[i], ann, ids, {"reset_sensory":pred}))
    assert [f["t"] for f in frames] == row["scoring_frames"]
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=(0,1), required=True)
    args = parser.parse_args()
    configure()
    cv2.setNumThreads(1)
    assert digest(PLAN) == EXPECTED_PLAN
    for size in ("small","base"):
        assert digest(ROOT / "weights" / f"cutie-{size}-mega.pth") == WEIGHT_HASHES[size]
    path, sha = CHECKPOINTS["40"]
    assert digest(HERE/path) == sha
    model = MemoryTranslator().cuda().eval()
    model.load_state_dict(torch.load(HERE/path, map_location="cuda", weights_only=True)["model"])
    networks = nets()
    for _,cfg in networks:
        cfg.max_internal_size = 480
    rows = [r for r in json.loads(PLAN.read_text())["cases"] if r["dataset"]=="MOSEv2"]
    assert len(rows) == 166
    folder = OUT / "reset"
    folder.mkdir(exist_ok=True, parents=True)
    program = digest(Path(__file__))
    for i,row in enumerate(work_order(rows,2)[args.worker],1):
        video = row["video"]
        sig = dict(video=video, program=program, plan=EXPECTED_PLAN, epoch40=sha)
        out = folder / (video+".json")
        if out.exists():
            assert json.loads(out.read_text())["signature"] == sig
            continue
        write_json(out, dict(signature=sig, frames=evaluate(row,networks,model)))
        print(i, video, flush=True)


if __name__ == "__main__":
    main()
