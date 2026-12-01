"""Paired first-output state substitutions on the frozen MOSEv2 validation plan."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from run import InferenceCore, extract_state, inject_state, mask, rgb

from build_manifest import HERE, digest, frame_paths, write_json
from collect import configure, work_order
from legacy_models import ROOT, nets
from translator import MemoryTranslator
from validate_all import CHECKPOINTS, OUTPUT, PLAN, score_pair
from validate_all_baselines import EXPECTED_PLAN, WEIGHT_HASHES

OUT = OUTPUT / "mose_state_diagnosis"
# All unspecified fields retain the deployed epoch-40 values.
KV = ("k", "s", "v")
AUX = ("sensory", "obj_v", "last_mask")
SWAPS = {
    "translated": (), "native_address": ("k", "s"), "native_value": ("v",),
    "native_kv": KV, "native_sensory": ("sensory",), "native_summary": ("obj_v",),
    "native_mask": ("last_mask",), "native_aux": AUX, "native_all": KV + AUX,
}


def copy_fields(target, reference, names):
    for name in names:
        if name == "last_mask":
            target.last_mask = reference.last_mask.clone()
            continue
        dest, src = ((target.memory.work_mem, reference.memory.work_mem) if name in KV
                     else (target.memory, reference.memory))
        original, replacement = getattr(dest, name), getattr(src, name)
        assert original.keys() == replacement.keys()
        assert all(original[k].shape == replacement[k].shape for k in original)
        setattr(dest, name, {k: v.clone() for k, v in replacement.items()})


@torch.inference_mode()
def evaluate(row, networks, translator):
    (small, scfg), (base, bcfg) = networks
    source, native = InferenceCore(small, scfg), InferenceCore(base, bcfg)
    paths = frame_paths(Path(row["rgb"]), "jpg")
    ann = Path(row["ann"])
    cut, first = row["cut"], row["first"]
    t = cut + 1
    assert row["scoring_frames"][0] == t
    for i in range(first, t+1):
        frame = rgb(paths[i])
        ids = row["prompts"].get(str(i))
        prompt = None
        if ids:
            gt = mask(ann / (paths[i].stem + ".png"), False)
            prompt = torch.as_tensor(np.where(np.isin(gt, ids), gt, 0), dtype=torch.long, device="cuda")
        if i < t:
            source.step(frame, prompt, ids)
            native.step(frame, prompt, ids)
    # Both prefix rollouts used their own predictions at the same scheduled writes.
    live = lambda core: [obj.id for _, obj in sorted(core.object_manager.tmp_id_to_obj.items())]
    assert live(source) == live(native)
    assert (source.curr_ti, source.last_mem_ti) == (native.curr_ti, native.last_mem_ti)
    a, b = source.memory.work_mem, native.memory.work_mem
    assert a.buckets == b.buckets and dict(a.perm_end_pt) == dict(b.perm_end_pt)
    snapshot = extract_state(source, mask_ids=live(source), cursor=cut-first)
    pred = {}

    def predict(core):
        prob = core.step(frame, prompt, ids, end=t == row["last"])
        return core.output_prob_to_mask(prob).to(torch.uint8).cpu().numpy()

    for method, names in SWAPS.items():
        core = inject_state(snapshot, base, bcfg)
        translator.translate_bank(core.memory.work_mem)
        copy_fields(core, native, names)
        pred[method] = predict(core)
        del core
    pred["small"], pred["base"] = predict(source), predict(native)
    assert np.array_equal(pred["base"], pred["native_all"]), row["video"]
    return score_pair(t, paths[t], ann, [int(o) for o in row["score_end"]], pred)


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
    folder = OUT / "raw"
    folder.mkdir(exist_ok=True, parents=True)
    script = digest(Path(__file__))
    for i, row in enumerate(work_order(rows, 2)[args.worker], 1):
        video = row["video"]
        signature = dict(video=video, plan=EXPECTED_PLAN, program=script, epoch40=sha)
        out = folder / (video + ".json")
        if out.exists():
            assert json.loads(out.read_text())["signature"] == signature
            continue
        result = evaluate(row, networks, model)
        write_json(out, dict(signature=signature, frame=result))
        print(i, video, flush=True)


if __name__ == "__main__":
    main()
