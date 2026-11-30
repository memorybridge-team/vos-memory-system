"""Enumerate score-blind candidates for the frozen Cutie FIFO evaluation."""
import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path("/workspace/cutie-p3-20261129")
DATA = Path("/workspace/j700qtcgrg/CMMT/data")
FULL = ROOT / "expanded/full2017-external20/manifests"
SALT = "cutie-p6-confirm-20261130"


def select(dataset):
    if dataset == "lvos":
        data = DATA / "LVOSv2/extracted/valid"
        meta = json.loads((data / "val_meta.json").read_text())["videos"]
    else:
        data = DATA / "M3VOS-manual/data"
        targets = json.loads((data.parent / "meta/target_object.json").read_text())
        meta = {v: targets[v] for v in (data / "ImageSets/val.txt").read_text().split()}
    used = set((FULL / f"{dataset}.txt").read_text().split())
    used.update((ROOT / f"expanded/{dataset}.txt").read_text().split())
    pool = sorted(set(meta) - used, key=lambda v: hashlib.sha256(f"{SALT}/{dataset}/{v}".encode()).digest())
    rows, skipped = [], []
    for v in pool:
        rgb_dir, ann_dir = data / "JPEGImages" / v, data / "Annotations" / v
        paths = sorted(rgb_dir.glob("*.jpg"), key=lambda p: int(p.stem))
        if len(paths) < 8 or {p.stem for p in paths} != {p.stem for p in ann_dir.glob("*.png")}:
            skipped.append([v, "unpaired or too short"])
            continue
        with Image.open(ann_dir / (paths[0].stem + ".png")) as mask:
            if mask.mode not in ("L", "P"):
                raise ValueError(f"non-indexed annotation {v}")
            ids = [i for i,n in enumerate(mask.histogram()) if n and i not in (0,255)]
        if dataset == "lvos":
            objects = meta[v]["objects"]
            expected = {int(k) for k in objects}
            full_range = all(int(obj["frame_range"]["start"]) == int(paths[0].stem)
                             and int(obj["frame_range"]["end"]) == int(paths[-1].stem) for obj in objects.values())
        else:
            expected = {int(k.removeprefix("obj_")) for k in meta[v]}
            full_range = True
        if not ids or set(ids) != expected or not full_range:
            skipped.append([v,"incomplete first-frame prompt or tracking range"])
            continue
        rows.append(dict(dataset=dataset, video=v, n=len(paths), ids=ids, rgb=str(rgb_dir),
                         ann=str(ann_dir), cuts=[len(paths)*pct//100 for pct in (25,50,75)]))
        if len(rows) == 20:
            break
    assert len(rows) == 20
    return dict(prior_excluded=sorted(used), skipped=skipped, cases=rows)


if __name__ == "__main__":
    print(json.dumps({ds:select(ds) for ds in ("lvos","m3vos")},indent=2))
