"""Make reproducible lists for the full GPU0 P3 evaluation."""
import argparse
import json
import re
from pathlib import Path
from zipfile import ZipFile

DATA = Path("/workspace/j700qtcgrg/CMMT/data")
LG = DATA / "LVOSv2/extracted/valid"
M3 = DATA / "M3VOS-manual/data"
DAVIS_BYTES = 832_766_765


def write_list(folder, name, items):
    dest = folder/f"{name}.txt"
    content = "\n".join(items)+"\n"
    if dest.exists() and dest.read_text() != content:
        raise ValueError(f"Existing manifest disagrees: {dest}")
    dest.write_text(content)


def paired(root, video):
    rgb = {p.stem for p in (root/"JPEGImages"/video).glob("*.jpg")}
    ann = {p.stem for p in (root/"Annotations"/video).glob("*.png")}
    if len(rgb) < 7 or rgb != ann:
        raise ValueError(f"Missing frames or masks: {root.name}/{video}")
    return len(rgb), min(rgb, key=int), max(rgb, key=int)


def external(run):
    from PIL import Image
    import numpy as np

    meta = json.loads((LG/"val_meta.json").read_text())["videos"]
    m3_list = (M3/"ImageSets/val.txt").read_text().split()
    if len(m3_list) != len(set(m3_list)) or len(meta) != 140 or len(m3_list) != 471:
        raise ValueError("Unexpected validation list membership")
    audit = {}
    for dataset, root, names in (("lvos", LG, meta), ("m3vos", M3, m3_list)):
        eligible, excluded = {}, {}
        for video in sorted(names):
            try:
                n, first, last = paired(root,video)
                with Image.open(root/"Annotations"/video/(first+".png")) as mask:
                    pixels = np.asarray(mask)
                    ids = sorted(int(o) for o in np.unique(pixels) if o not in (0, 255))
                if pixels.ndim != 2 or not ids:
                    raise ValueError("No indexed first-frame object")
                if dataset == "lvos":
                    objects = meta[video]["objects"]
                    if set(objects) != {str(o) for o in ids} or any(
                            item["frame_range"]["start"] != first for item in objects.values()):
                        raise ValueError("Includes objects initialized after the first supplied frame")
                eligible[video] = {"frames":n, "first":first, "last":last, "ids":ids}
            except (ValueError, OSError) as error:
                excluded[video] = str(error)
        if len(eligible) < 20:
            raise ValueError(f"Only {len(eligible)} eligible videos for {dataset}")
        videos = list(eligible)
        picks = [videos[i*(len(videos)-1)//19] for i in range(20)]
        write_list(run/"manifests",dataset,picks)
        audit[dataset] = {"listed":len(names), "eligible":len(eligible), "excluded":excluded,
                          "selected":{v:eligible[v] for v in picks}}
    (run/"manifests/external.json").write_text(json.dumps(audit,indent=2)+"\n")


def davis(run):
    src = run/"assets/DAVIS-2017-trainval-480p.zip"
    dest = run/"assets/davis2017"
    if src.stat().st_size != DAVIS_BYTES:
        raise ValueError("Official ZIP size differs")
    with ZipFile(src) as archive:
        members = archive.namelist()
        if len(members) != len(set(members)):
            raise ValueError("Duplicate ZIP members")
        splits = {split:archive.read(f"DAVIS/ImageSets/2017/{split}.txt").decode().split()
                  for split in ("train", "val")}
        if [len(splits[s]) for s in ("train","val")] != [60,30] or len(set(sum(splits.values(), []))) != 90:
            raise ValueError("Official split names differ")
        resources = re.compile(r"DAVIS/(JPEGImages|Annotations)/480p/([\w-]+)/\d{5}\.(jpg|png)")
        files = [f for f in members if resources.fullmatch(f)]
        # ZipFile checks CRC while reading each selected file.
        for f in files:
            data = archive.read(f)
            target = dest/f.removeprefix("DAVIS/")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        coverage = {}
        for split, videos in splits.items():
            counts = {}
            for video in videos:
                n, first, last = paired_480p(dest,video)
                if first != "00000" or int(last)+1 != n:
                    raise ValueError(f"DAVIS frame positions differ: {video}")
                counts[video] = n
            write_list(run/"manifests",f"d17-{split}",videos)
            coverage[split] = counts
    (run/"manifests/davis.json").write_text(json.dumps(coverage,indent=2)+"\n")


def paired_480p(root, video):
    rgb = {p.stem for p in (root/"JPEGImages/480p"/video).glob("*.jpg")}
    ann = {p.stem for p in (root/"Annotations/480p"/video).glob("*.png")}
    if len(rgb) < 7 or rgb != ann:
        raise ValueError(f"Missing DAVIS frames or masks: {video}")
    return len(rgb), min(rgb), max(rgb)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("which",choices=("external","davis"))
    p.add_argument("run",type=Path)
    args = p.parse_args()
    (external if args.which=="external" else davis)(args.run)
