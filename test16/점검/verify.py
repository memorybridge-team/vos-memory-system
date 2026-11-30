"""Read-only checks for the M3VOS target set, DAVIS weighting and training initialization."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text())


def check_m3(root):
    from PIL import Image

    plan = read(root / "expanded/memory-benefit/plan.json")
    count = 0
    for row in plan:
        if row["dataset"] != "m3vos":
            continue
        annotations = Path(row["ann"])
        targets = read(annotations.parents[2] / "meta/target_object.json")[row["video"]]
        metadata_ids = {int(k.removeprefix("obj_")) for k in targets}
        count += len(metadata_ids)
        initial = set(row["ids"])
        missing = {}
        for frame in sorted(annotations.glob("*.png"), key=lambda path: int(path.stem)):
            with Image.open(frame) as im:
                present = {i for i, n in enumerate(im.histogram()) if n and i not in (0, 255)}
            for obj in present - initial:
                missing.setdefault(obj, []).append(frame.stem)
        if initial != metadata_ids or missing:
            print(row["video"], "initial", sorted(initial), "metadata", sorted(metadata_ids))
            for obj, frames in missing.items():
                print("omitted", obj, "first", frames[0], "last", frames[-1], "frames", len(frames))
    print("M3VOS metadata targets", count)


def check_weighting(root):
    prior = root / "expanded/full2017-external20/results/d17-val"
    follow = root / "expanded/memory-benefit/results/d17-val"
    by_method = {}
    names = read(root / "translator-fifo-v1/split.json")["official_val"]
    for video in names:
        paths = {m: prior / video / "t5" / (m + ".json") for m in ("small", "base", "mask", "direct")}
        paths["mask_only"] = follow / video / "t5/mask_only.json"
        paths["translator"] = root / "p6-fifo-v1/raw/d17-val" / video / "t5.json"
        reference_frames = None
        for name, path in paths.items():
            frames = read(path)["frames"]
            keys = [(f["frame"], f["t"], sorted(f["scores"])) for f in frames]
            if reference_frames is None:
                reference_frames = keys
            assert keys == reference_frames
            scores = [100 * mean(mean(f["scores"][obj]) for f in frames) for obj in frames[0]["scores"]]
            by_method.setdefault(name, []).append(scores)
    for name, videos in by_method.items():
        print(name, "video mean", mean(map(mean, videos)),
              "object mean", mean(x for video in videos for x in video))


def check_initialization(root):
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    sys.path.insert(0, str(root / "upstream"))
    sys.path.insert(0, str(root / "translator-fifo-v1"))
    from cutie.inference.utils.args_utils import get_dataset_cfg
    from cutie.model.cutie import CUTIE
    from translator import MemoryTranslator

    def fingerprint():
        first_weight = MemoryTranslator().address[0].weight.detach().numpy()
        return hashlib.sha256(first_weight.tobytes()).hexdigest()[:16]

    torch.manual_seed(20261130)
    print("pairs cached, new training", fingerprint())
    torch.manual_seed(20261130)
    for size in ("small", "base"):
        with initialize_config_dir(version_base="1.3", config_dir=str(root / "upstream/cutie/config")):
            cfg = compose(config_name="eval_config", overrides=[f"model={size}", "dataset=d17-val"])
        get_dataset_cfg(cfg)
        with open_dict(cfg.model):
            cfg.model.resnet_model_path = str(root / "weights")
        model = CUTIE(cfg)
        weights = torch.load(root / "weights" / f"cutie-{size}-mega.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(weights, strict=True)
        print(size, "parameters", sum(p.numel() for p in model.parameters()))
    print("pairs generated, new training", fingerprint())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", nargs="+", choices=("m3", "weighting", "init"))
    parser.add_argument("--root", type=Path, default=Path("/workspace/cutie-p3-20261129"))
    args = parser.parse_args()
    checks = {"m3": check_m3, "weighting": check_weighting, "init": check_initialization}
    for name in args.checks:
        checks[name](args.root)
