"""Audit paired MOSEv2 results, average objects then videos, and resample videos."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import fmean

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE / "full_validation"
OUT = ROOT / "mose_state_diagnosis"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def per_video(frames, method):
    tracks = defaultdict(list)
    for row in frames:
        for obj, jf in row["scores"][method].items():
            tracks[obj].append(50*sum(jf))
    return fmean(fmean(values) for values in tracks.values())


def visibility_contributions(frames, method, reference, reference_method):
    # Keep the original object, frame and video denominators in both terms.
    sums = Counter()
    counts = Counter()
    for frame, ref in zip(frames, reference):
        for obj, jf in frame["scores"][method].items():
            visible = int(obj) in frame["present"]
            diff = 50*(sum(jf)-sum(ref["scores"][reference_method][obj]))
            counts[obj] += 1
            sums[obj, visible] += diff
    return [fmean(sums[obj, state]/n for obj, n in counts.items()) for state in (False, True)]


def interval(d):
    rng = np.random.default_rng(20261201)
    sample = rng.choice(d, (10000, len(d))).mean(1)
    lo, hi = np.quantile(sample, [.025, .975])
    return dict(delta=float(d.mean()), low=float(lo), high=float(hi))


def table(rows):
    a = {m: np.array([v[m] for v in rows]) for m in rows[0]}
    result = {m: dict(jf=float(v.mean()), **interval(v-a["translated"])) for m, v in a.items()}
    # With all four cells available, report conditional effects and their interaction.
    comparisons = {
        "kv_given_native_aux": a["base"]-a["native_aux"],
        "aux_given_native_kv": a["base"]-a["native_kv"],
        "kv_aux_interaction": a["base"]-a["native_aux"]-a["native_kv"]+a["translated"],
        "kv_vs_aux": a["native_kv"]-a["native_aux"],
        "sensory_vs_kv": a["native_sensory"]-a["native_kv"],
        "aux_vs_sensory": a["native_aux"]-a["native_sensory"],
        "base_vs_sensory": a["base"]-a["native_sensory"],
        "native_sensory_vs_reset": a["native_sensory"]-a["reset_sensory"],
        "reset_vs_small": a["reset_sensory"]-a["small"],
    }
    return dict(methods=result, contrasts={k: interval(v) for k, v in comparisons.items()})


def main():
    plan_file = ROOT / "plan.json"
    plan = read(plan_file)
    rows = [r for r in plan["cases"] if r["dataset"] == "MOSEv2"]
    ids = {r["video"] for r in rows}
    assert len(ids) == len(rows) == 166
    for folder in ("raw", "suffix", "reset"):
        assert {p.stem for p in (OUT / folder).glob("*.json")} == ids
    plan_sha = sha(plan_file)
    programs = [sha(HERE / name) for name in ("diagnose_mose.py","diagnose_mose_suffix.py","diagnose_mose_reset.py")]
    firsts, suffixes = [], []
    contributions = defaultdict(list)
    mismatch = Counter()
    score_diffs = defaultdict(list)
    frame_count = objects = 0
    saved_csv = ROOT / "baselines/per_video.csv"
    with saved_csv.open() as src:
        historical = {r["video"]:r for r in csv.DictReader(src) if r["dataset"]=="MOSEv2"}
    for r in rows:
        vid = r["video"]
        data = read(OUT / "raw" / (vid+".json"))
        data_s = read(OUT / "suffix" / (vid+".json"))
        data_z = read(OUT / "reset" / (vid+".json"))
        for item, program in zip((data, data_s, data_z), programs):
            assert item["signature"]["video"] == vid and item["signature"]["plan"] == plan_sha
            assert item["signature"]["program"] == program
            assert item["signature"]["epoch40"] == plan["checkpoints"]["40"]
        assert data_s["signature"]["substitutions"] == programs[0]
        first = data["frame"]
        frames = data_s["frames"]
        archives = [read(folder / ("MOSEv2-"+vid+".json"))["frames"]
                    for folder in [ROOT/"raw", ROOT/"baselines/raw"]]
        assert first["t"] == r["cut"]+1
        assert first["label_hash"]["native_all"] == first["label_hash"]["base"]
        for branch in frames[0]["label_hash"]:
            assert first["label_hash"][branch] == frames[0]["label_hash"][branch]
        assert [f["t"] for f in frames] == r["scoring_frames"]
        assert len(frames) == len(archives[0]) == len(archives[1])
        for f, e, b in zip(frames, *archives):
            assert (f["t"], f["frame"], f["present"]) == (e["t"], e["frame"], e["present"])
            assert (f["t"], f["frame"], f["present"]) == (b["t"], b["frame"], b["present"])
            assert all(set(scores) == set(r["score_end"]) for scores in f["scores"].values())
        reset = data_z["frames"]
        assert len(reset) == len(frames)
        for z, f in zip(reset, frames):
            assert (z["t"], z["frame"], z["present"]) == (f["t"], f["frame"], f["present"])
            assert set(z["scores"]["reset_sensory"]) == set(r["score_end"])
        firsts.append({m:per_video([first],m) for m in first["scores"]})
        firsts[-1]["reset_sensory"] = per_video(reset[:1], "reset_sensory")
        results = {m:per_video(frames,m) for m in frames[0]["scores"]}
        results["reset_sensory"] = per_video(reset, "reset_sensory")
        for method, key, arch in (("translated","40",archives[0]),("base","base",archives[1]),
                                  ("small","small",archives[1])):
            mismatch[method] += first["label_hash"][method] != arch[0]["label_hash"][key]
            score_diffs[method].append(abs(firsts[-1][method]-per_video(arch[:1],key)))
            results[method] = per_video(arch, key)
            assert abs(results[method]-float(historical[vid][key+"_JF"])) < 1e-7
        for method in list(frames[0]["scores"])+["reset_sensory"]:
            observed = reset if method == "reset_sensory" else frames
            parts = visibility_contributions(observed, method, archives[0], "40")
            assert abs(sum(parts)-(results[method]-results["translated"])) < 1e-7
            contributions[method].append(parts)
        suffixes.append(results)
        frame_count += len(frames)
        objects += len(r["score_end"])
    output = dict(videos=len(ids), objects=objects, frames=frame_count, plan_sha256=plan_sha,
                  program_sha256=programs, epoch40_sha256=plan["checkpoints"]["40"],
                  bootstrap_video_samples=10000, seed=20261201,
                  first_hash_mismatches_with_archive=dict(mismatch),
                  max_first_jf_difference_with_archive={m:max(v) for m,v in score_diffs.items()},
                  suffix_contribution_vs_translated={
                      m: dict(zip(("absent", "visible"), np.mean(v, axis=0).tolist()))
                      for m,v in contributions.items()},
                  first=table(firsts), suffix=table(suffixes))
    (OUT/"summary.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    with (OUT/"per_video.csv").open("w",newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow(["video","window","method","JF"])
        for row, f, s in zip(rows, firsts, suffixes):
            for window, metrics in (("first",f),("suffix",s)):
                writer.writerows((row["video"],window,m,v) for m,v in metrics.items())


if __name__ == "__main__":
    main()
