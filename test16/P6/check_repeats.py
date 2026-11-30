"""Audit DAVIS replication and summarize per-video warm latency and quality windows."""
import csv
import json
from statistics import mean, median

from compare_davis import CHECKPOINT_HASH, OUT, P3, P4, interval, select_rows


def main():
    videos = sorted(json.loads((P4 / "split.json").read_text())["official_val"])
    source = P3 / "followup/paired.csv"
    windows = ["first", "free_suffix", "suffix"]
    refs = {w: select_rows(source, videos, ["mask_only"], w) for w in windows}
    records = []
    for video in videos:
        case = json.loads((OUT / "raw/d17-val" / video / "t5.json").read_text())
        assert (case["dataset"], case["video"], case["cut"], case["epoch"], case["checkpoint"]) == (
            "d17-val", video, 5, 36, CHECKPOINT_HASH)
        fs = case["frames"]
        assert [f["t"] for f in fs] == list(range(6, 6 + len(fs)))
        scores = [100 * mean(mean(jf) for jf in f["scores"].values()) for f in fs]
        tr = dict(first=scores[0], free_suffix=mean(scores[1:]), suffix=mean(scores))
        old = json.loads((P4 / "val" / (video + ".json")).read_text())
        assert old["epoch"] == 36
        previous_delta = tr["suffix"] - old["scores"]["translator"]
        trials = case["through_first_trials"]
        assert len(trials) == 3 and all(t["ms"] > 0 and t["extra_peak_bytes"] >= 0 for t in trials)
        record = dict(video=video, frames=len(fs), previous_delta=previous_delta, ms=median(t["ms"] for t in trials),
                      MiB=median(t["extra_peak_bytes"] for t in trials)/2**20)
        for w in windows:
            record[w] = tr[w]
            record["delta_" + w] = tr[w] - float(refs[w][video, "mask_only"]["JF"])
        records.append(record)
    with (OUT / "davis_t5_repeats.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    print("videos", len(records), "frames", sum(r["frames"] for r in records),
          "ms", median(r["ms"] for r in records), "MiB", median(r["MiB"] for r in records))
    print("prior deviations > 1e-8", [(r["video"], r["previous_delta"]) for r in records if abs(r["previous_delta"]) > 1e-8])
    for w in windows:
        ds = [r["delta_" + w] for r in records]
        print(w, "translator", mean(r[w] for r in records), "delta", mean(ds), "CI", interval(ds))

    timing = [json.loads((OUT / "timing" / (v + ".json")).read_text()) for v in videos]
    assert all(r["video"] == v and r["checkpoint"] == CHECKPOINT_HASH for r,v in zip(timing, videos))
    for m in ("direct", "mask_only", "translator", "mask", "replay"):
        trials = [r["trials"][m] for r in timing]
        assert all(len(t) == 3 for t in trials)
        ms = median(median(x["ms"] for x in t) for t in trials)
        mib = median(median(x["extra_peak_bytes"] for x in t) for t in trials) / 2**20
        matches = sum(r["matches_prior_first"][m] for r in timing)
        print(m, "median_ms", ms, "median_extra_MiB", mib, "matches", matches)


if __name__ == "__main__":
    main()
