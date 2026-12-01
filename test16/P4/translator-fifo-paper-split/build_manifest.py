"""Bind the Cutie experiment to the exact paper video IDs and verified prompt frames."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
SERVER = Path("/workspace/j700qtcgrg")
DATA = SERVER / "CMMT/data"
CONTRACT = SERVER / "CMMT-training-contracts"
FROZEN = CONTRACT / "splits/mosev2_90_05_05_v1"
PAPER_RUN = CONTRACT / (
    "runs/r2-20261009T043718Z/r2-gpu-nccl-20261009T074116Z/"
    "training/delivery-final-validation-r2"
)
CUTOFFS = {"MOSEv2": {"train": 2963, "validation": 166},
           "LVOSv2": {"train": 420, "validation": 140}}
PINNED_SPLIT = "9899ed2b3486c393b8f5981a13f57134c383b96da299973f022dddc310035f09"


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def frame_paths(directory, extension):
    return sorted(directory.glob(f"*.{extension}"), key=lambda p: int(p.stem))


def mask_ids(path):
    with Image.open(path) as im:
        if im.mode not in ("P", "L"):
            raise ValueError(f"Expected indexed mask at {path}")
        return {i for i, pixels in enumerate(im.histogram()) if pixels and i not in (0, 255)}


def main():
    frozen_path = FROZEN / "split_manifest.json"
    assert digest(frozen_path) == PINNED_SPLIT == digest(PAPER_RUN / frozen_path.name)
    frozen = json.loads(frozen_path.read_text())
    membership = {r["video_id"]: r["role"] for r in frozen["membership"]}
    assert frozen["seed"] == 7 and Counter(membership.values()) == {
        "train": 3300, "validation": 183, "internal-test": 183,
    }
    roots = {"MOSEv2": DATA / "MOSEv2/extracted/train",
             "LVOSv2": DATA / "LVOSv2/extracted"}
    lvos = {role: json.loads((roots["LVOSv2"] / partition / meta).read_text())["videos"]
            for role, partition, meta in (("train", "train", "train_meta.json"),
                                           ("validation", "valid", "val_meta.json"))}
    assert set(lvos["train"]).isdisjoint(lvos["validation"])
    index_path = PAPER_RUN / "index.json"
    groups = defaultdict(list)
    for entry in json.loads(index_path.read_text())["entries"]:
        c = entry["case"]
        groups[c["dataset"], c["training_role"], c["video_id"]].append(entry)
    results = []
    for (ds, role, video), cases in sorted(groups.items()):
        if ds == "MOSEv2":
            assert membership[video] == role
            root = roots[ds]
        else:
            assert ds == "LVOSv2" and video in lvos[role]
            root = roots[ds] / ("train" if role == "train" else "valid")
        rgb_dir = root / "JPEGImages" / video
        ann_dir = root / "Annotations" / video
        rgb = frame_paths(rgb_dir, "jpg")
        assert rgb
        prompts = {}
        stops = {}
        for entry in cases:
            c = entry["case"]
            obj = int(c["object_id"])
            p = entry["runtime_prompt_frame"]
            stop = entry["runtime_switch_frame"]
            assert entry["prompt_contract_status"] == "MATCH"
            assert 0 < obj < 255 and 0 <= p < stop < len(rgb), (video, obj, p, stop, len(rgb))
            assert int(rgb[p].stem) == int(c["first_prompt_frame"]), (video, obj, p)
            assert int(rgb[stop].stem) == int(c["switch_frame"]), (video, obj, stop)
            prompts[obj] = min(prompts.get(obj, p), p)
            stops[obj] = max(stops.get(obj, stop), stop)
        by_frame = defaultdict(list)
        for obj, i in sorted(prompts.items()):
            gt = ann_dir / (rgb[i].stem + ".png")
            assert obj in mask_ids(gt), (video, obj, i, gt)
            by_frame[i].append(obj)
        first, last = min(prompts.values()), max(stops.values())
        results.append(dict(dataset=ds, role=role, video=video, rgb=str(rgb_dir),
                            ann=str(ann_dir), n=len(rgb), first=first, last=last,
                            prompts={str(k): v for k,v in sorted(by_frame.items())},
                            stops={str(k): v for k,v in sorted(stops.items())}))
    for ds, roles in CUTOFFS.items():
        for role, n in roles.items():
            selected = [r for r in results if r["dataset"] == ds and r["role"] == role]
            assert len(selected) == n
            ids = {r["video"] for r in selected}
            if ds == "LVOSv2":
                assert ids == set(lvos[role])
            print(ds, role, n, sum(r["last"]-r["first"]+1 for r in selected), flush=True)
    write_json(HERE / "manifest.json", dict(
        source_split_sha256=PINNED_SPLIT, source_index_sha256=digest(index_path),
        original_mose_membership=membership, videos=results,
    ))


if __name__ == "__main__":
    main()
