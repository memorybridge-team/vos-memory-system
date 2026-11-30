"""Matched warm switching time from current RGB ready to first output on DAVIS t=5."""
import hashlib
import json
import random

import numpy as np
import torch
from evaluate_fifo import CHECKPOINT, MODEL_DIR, OUT, PRIOR, MemoryTranslator
from run import InferenceCore, extract_state, inject_state, rgb, save, timed
from train import SOURCE, inputs, nets, setup

METHODS = ("direct", "translator", "mask_only", "mask", "replay")


@torch.inference_mode()
def main():
    setup()
    path = MODEL_DIR / "best.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == CHECKPOINT
    translator = MemoryTranslator().cuda().eval()
    translator.load_state_dict(torch.load(path, map_location="cuda", weights_only=True)["model"])
    (small, scfg), (base, bcfg) = nets()
    directory = OUT / "timing"
    directory.mkdir(exist_ok=True)
    names = json.loads((MODEL_DIR / "split.json").read_text())["official_val"]
    for video in names:
        dest = directory / (video + ".json")
        if dest.exists():
            continue
        paths, prompt, ids, _ = inputs(video)
        cut = 5
        source = InferenceCore(small, scfg)
        anchors = {}
        for t, path in enumerate(paths[:cut + 1]):
            prob = source.step(rgb(path), prompt if t == 0 else None, ids if t == 0 else None)
            hard = source.output_prob_to_mask(prob)
            for obj in ids:
                if torch.any(hard == obj):
                    anchors[obj] = (t, hard)
        current = rgb(paths[cut + 1])
        selected = {t: labels for t, labels in anchors.values() if t}

        def switch(method):
            if method in ("direct", "translator"):
                snap = extract_state(source, mask_ids=ids, cursor=cut)
                core = inject_state(snap, base, bcfg)
                if method == "translator":
                    translator.translate_bank(core.memory.work_mem)
                pred = core.step(current)
            else:
                core = InferenceCore(base, bcfg)
                if method == "mask_only":
                    core.curr_ti = cut
                    pred = core.step(current, hard, ids)
                else:
                    core.step(rgb(paths[0]), prompt, ids)
                    if method == "replay":
                        for frame_path in paths[1:cut + 1]:
                            core.step(rgb(frame_path))
                    else:
                        for t in sorted(selected):
                            core.curr_ti = t - 1
                            core.step(rgb(paths[t]), selected[t], ids)
                        core.curr_ti = cut
                    pred = core.step(current)
            return core, core.output_prob_to_mask(pred)

        trials = {m: [] for m in METHODS}
        hashes = {}
        order = list(METHODS)
        rng = random.Random("P6-20261130-" + video)
        for i in range(4):
            rng.shuffle(order)
            for m in order:
                (core, pred), cost = timed(lambda: switch(m))
                digest = hashlib.sha256(pred.cpu().numpy().astype(np.int32).tobytes()).hexdigest()
                if i == 0:
                    hashes[m] = digest
                else:
                    assert digest == hashes[m]
                    trials[m].append(cost)
                del pred, core
        prior = PRIOR / "results/d17-val" / video / "t5"
        full = SOURCE / "results/d17-val" / video / "t5"
        sources = {m: prior / (m + ".json") for m in ("replay", "direct", "mask_only")}
        sources["mask"] = full / "mask.json"
        sources["translator"] = OUT / "raw/d17-val" / video / "t5.json"
        matches = {m: hashes[m] == json.loads(p.read_text())["frames"][0]["label_hash"]
                   for m, p in sources.items()}
        save(dest, dict(video=video, cut=cut, checkpoint=CHECKPOINT, historical_mask_frames=1+len(selected),
                        trials=trials, first_hash=hashes, matches_prior_first=matches))
        print(video, matches, flush=True)


if __name__ == "__main__":
    main()
