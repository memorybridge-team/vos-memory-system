"""Frozen-checkpoint replay-free continuation on official DAVIS val, cut t=5."""
import json
from statistics import mean, median

import torch
from run import InferenceCore, extract_state, inject_state, rgb, score_frame, timed
from train import OUT, SOURCE, inputs, nets, setup, split, write_json
from translator import MemoryTranslator


@torch.inference_mode()
def main():
    setup()
    split_info = split()
    model = MemoryTranslator().cuda().eval()
    ckpt = torch.load(OUT / "best.pt", weights_only=True, map_location="cuda")
    model.load_state_dict(ckpt["model"])
    (small, scfg), (base, bcfg) = nets()
    cut = 5
    records = []
    directory = OUT / "val"
    directory.mkdir(exist_ok=True)
    for v in split_info["official_val"]:
        dest = directory / f"{v}.json"
        if not dest.exists():
            paths, prompt, ids, ann = inputs(v)
            source = InferenceCore(small, scfg)
            for t, path in enumerate(paths[:cut + 1]):
                source.step(rgb(path), prompt if t == 0 else None, ids if t == 0 else None)
            frame = rgb(paths[cut + 1])
            def switch():
                snap = extract_state(source, mask_ids=ids, cursor=cut)
                target = inject_state(snap, base, bcfg)
                model.translate_bank(target.memory.work_mem)
                return target, target.output_prob_to_mask(target.step(frame))
            (core, pred), cost = timed(switch)
            scores = []
            for t in range(cut + 1, len(paths)):
                if t > cut + 1:
                    pred = core.output_prob_to_mask(core.step(rgb(paths[t]), end=t == len(paths)-1))
                scores.append(score_frame(t, paths[t], ann, ids, pred.cpu().numpy(), False))
            folder = SOURCE / "results/d17-val" / v / f"t{cut}"
            def jf(frames):
                return 100 * mean(mean(mean(x) for x in f["scores"].values()) for f in frames)
            group = {"translator": jf(scores)}
            for method in ("direct", "replay", "mask"):
                old = json.loads((folder / (method + ".json")).read_text())["frames"]
                assert [(x["t"], x["frame"]) for x in old] == [(x["t"], x["frame"]) for x in scores]
                group[method] = jf(old)
            write_json(dest, dict(video=v, epoch=ckpt["epoch"], scores=group, switch_through_first=cost))
        records.append(json.loads(dest.read_text()))
    assert len(records) == 30 and all(r["epoch"] == ckpt["epoch"] for r in records)
    write_json(OUT / "val_summary.json", dict(videos=len(records), epoch=ckpt["epoch"], cut=cut,
               JF={m:mean(r["scores"][m] for r in records) for m in records[0]["scores"]},
               through_first_ms_median=median(r["switch_through_first"]["ms"] for r in records),
               extra_peak_MiB_median=median(r["switch_through_first"]["extra_peak_bytes"]/2**20 for r in records)))


if __name__ == "__main__":
    main()
