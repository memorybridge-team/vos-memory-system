"""Audit completed method files, produce paired video/cut tables; run on partial or full outputs."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

METHODS = ("small", "base", "replay", "mask", "direct", "restore_small", "restore_base",
           "oracle_kv", "oracle_address", "oracle_value", "oracle_sensory", "oracle_summary",
           "oracle_mask", "zero_value", "zero_sensory", "zero_summary", "zero_mask")
MEAN = statistics.mean


def write_table(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def summarize(root, out, pilot=None):
    rows, partial, replications = [], [], []
    for case in sorted(root.glob("*/*/t*/case.json")):
        m = json.loads(case.read_text())
        cut = m["cut"]
        if any(not (case.parent/(k+".json")).exists() for k in METHODS):
            partial.append(str(case.parent.relative_to(root)))
            continue
        control = {}
        local = {}
        for k in METHODS:
            data = json.loads((case.parent/(k+".json")).read_text())
            frames = data["frames"]
            assert [f["t"] for f in frames] == list(range(cut+1,m["frame_count"]))
            ids = {str(i) for i in m["ids"]}
            assert all(set(f["scores"]) == ids for f in frames)
            hashes = [f["label_hash"] for f in frames]
            if k in ("small","base"):
                control[k] = hashes
            if k in ("replay","restore_base","restore_small"):
                assert hashes == control["small" if k == "restore_small" else "base"]
            js = [MEAN(v[0] for v in f["scores"].values())*100 for f in frames]
            fs = [MEAN(v[1] for v in f["scores"].values())*100 for f in frames]
            visible = [100*MEAN(f["scores"][str(i)]) for f in frames for i in f["present"]]
            local[k]=data
            rows.append(dict(dataset=m["dataset"], video=m["video"], cut=cut, method=k,
                             objects=len(ids), frames=len(frames), J=MEAN(js), F=MEAN(fs),
                             JF=(MEAN(js)+MEAN(fs))/2, first_JF=(js[0]+fs[0])/2,
                             visible_object_frames=len(visible), visible_JF=MEAN(visible) if visible else None,
                             switch_ms=data["switch"]["ms"] if data["switch"] else None,
                             switch_extra_peak_bytes=data["switch"]["extra_peak_bytes"] if data["switch"] else None,
                             small_export_ms=m["export"]["small"]["ms"], snapshot_bytes=m["bytes"]["small"]))
        if pilot and m["dataset"]=="d17-val" and (pilot/f"{m['video']}-t{cut}.json").is_file():
            past=json.loads((pilot/f"{m['video']}-t{cut}.json").read_text())
            count=0
            for old in past["frames"]:
                for k,scores in old["methods"].items():
                    assert scores == local[k]["frames"][old["t"]-cut-1]["scores"], (m["video"],cut,k,old["t"])
                    count+=1
            replications.append(dict(video=m["video"],cut=cut,method_frames_identical=count))
    write_table(out/"per_video.csv",rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"],row["cut"],row["method"]].append(row)
    aggregates = []
    for (ds,cut,k), group in sorted(groups.items()):
        aggregates.append(dict(dataset=ds,cut=cut,method=k,videos=len(group),
                               **{name:MEAN(row[name] for row in group) for name in ("J","F","JF","first_JF")}))
    write_table(out/"by_split.csv",aggregates)
    (out/"audit.json").write_text(json.dumps(dict(completed_cases=len(rows)//len(METHODS),
        partial_cases=partial,pilot_replications=replications),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--pilot",type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    summarize(a.root,a.out,a.pilot)
