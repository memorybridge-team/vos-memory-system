"""Evaluate the frozen FIFO translator on P3's sequence manifests and cut definitions."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from run import InferenceCore, extract_state, inject_state, mask, rgb, save, score_frame, timed
from train import ROOT, OUT as MODEL_DIR, nets, setup
from translator import MemoryTranslator

CHECKPOINT = "15a1a4b9a19282230fce81402436ee92a48968b72f155ac4a5aff9a31bdb3b8a"
PRIOR = ROOT / "expanded/memory-benefit"
OUT = Path(__file__).resolve().parent


@torch.inference_mode()
def run_case(row, cut, networks, model):
    paths = sorted(Path(row["rgb"]).glob("*.jpg"), key=lambda p: int(p.stem))
    ann = Path(row["ann"])
    ids = row["ids"]
    assert len(paths) == row["n"] and 0 <= cut < len(paths) - 1
    labels = mask(ann / (paths[0].stem + ".png"), False)
    labels[labels == 255] = 0
    assert sorted(i for i in np.unique(labels).tolist() if i) == sorted(ids)
    prompt = torch.from_numpy(labels.astype(np.int64)).cuda()
    (small, scfg), (base, bcfg) = networks
    scfg.max_internal_size = bcfg.max_internal_size = -1 if row["dataset"] == "d17-val" else 480
    source = InferenceCore(small, scfg)
    for index, path in enumerate(paths[:cut + 1]):
        source.step(rgb(path), prompt if index == 0 else None, ids if index == 0 else None)
    current = rgb(paths[cut + 1])

    def switch():
        bank = extract_state(source, mask_ids=ids, cursor=cut)
        target = inject_state(bank, base, bcfg)
        model.translate_bank(target.memory.work_mem)
        pred = target.output_prob_to_mask(target.step(current))
        return target, pred

    # Warm the allocator and kernels once. Each timed trial starts with a fresh Base core.
    warm_core, reference = switch()
    reference = reference.cpu()
    del warm_core
    trials = []
    for i in range(3):
        (core, pred), cost = timed(switch)
        assert torch.equal(reference, pred.cpu())
        trials.append(cost)
        if i != 2:
            del core, pred

    frames = []
    for t in range(cut + 1, len(paths)):
        if t > cut + 1:
            pred = core.output_prob_to_mask(core.step(rgb(paths[t]), end=t == len(paths)-1))
        frames.append(score_frame(t, paths[t], ann, ids, pred.cpu().numpy().astype(np.int32), False))
    jf = 100 * mean(mean(mean(x) for x in f["scores"].values()) for f in frames)
    direct = json.loads((PRIOR / "results" / row["dataset"] / row["video"] / f"t{cut}/direct.json").read_text())
    assert [(f["t"], f["frame"], set(map(int, f["scores"]))) for f in direct["frames"]] == [
        (f["t"], f["frame"], set(map(int, f["scores"]))) for f in frames]
    return dict(dataset=row["dataset"], video=row["video"], cut=cut, epoch=36, checkpoint=CHECKPOINT,
                through_first_trials=trials, JF=jf, frames=frames)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=["d17-val", "lvos", "m3vos"], required=True)
    parser.add_argument("--cuts", nargs="+", choices=["t5", "mid"], required=True)
    args = parser.parse_args()
    setup()
    path = MODEL_DIR / "best.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == CHECKPOINT
    model = MemoryTranslator().cuda().eval()
    checkpoint = torch.load(path, weights_only=True, map_location="cuda")
    assert checkpoint["epoch"] == 36
    model.load_state_dict(checkpoint["model"])
    networks = nets()
    plan = json.loads((PRIOR / "plan.json").read_text())
    for row in plan:
        if row["dataset"] not in args.datasets:
            continue
        for label in args.cuts:
            cut = 5 if label == "t5" else row["n"] // 2
            assert cut in row["cuts"]
            folder = OUT / "raw" / row["dataset"] / row["video"]
            folder.mkdir(exist_ok=True, parents=True)
            dest = folder / f"t{cut}.json"
            if not dest.exists():
                save(dest, run_case(row, cut, networks, model))
                print(row["dataset"], row["video"], cut, flush=True)


if __name__ == "__main__":
    main()
