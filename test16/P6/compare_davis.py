"""Rebuild the matched DAVIS t=5 comparison from P3 and P4 artifacts."""
import csv
import json
import math
import random
from pathlib import Path
from statistics import mean, median

OUT = Path(__file__).resolve().parent
P3 = OUT.parent / "P3"
P4 = OUT.parent / "P4/translator-fifo-v1"
CHECKPOINT_HASH = "15a1a4b9a19282230fce81402436ee92a48968b72f155ac4a5aff9a31bdb3b8a"
METHODS = {
    "small": "Small 단독",
    "base": "Base 단독",
    "direct": "직접 복사",
    "replay": "Base 전체 재생",
    "mask": "첫 프레임·최근 관측 마스크 재시작 (O+LV)",
    "mask_only": "직전 Small 마스크로 재시작",
    "translator": "Translator v1",
}


def select_rows(path, videos, methods, window=None):
    result = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["dataset"] != "d17-val" or row["cut"] != "5" or row["method"] not in methods:
                continue
            if window and row["window"] != window:
                continue
            key = (row["video"], row["method"])
            assert key not in result
            result[key] = row
    assert set(result) == {(video, method) for video in videos for method in methods}
    return result


def interval(delta):
    rng = random.Random(20261130)
    draws = sorted(mean(rng.choices(delta, k=len(delta))) for _ in range(10000))
    def quantile(p):
        i = p * (len(draws) - 1)
        f = i % 1
        return draws[int(i)] * (1 - f) + draws[math.ceil(i)] * f
    return quantile(.025), quantile(.975)


def main():
    split = json.loads((P4 / "split.json").read_text())
    videos = sorted(split["official_val"])
    assert len(set(videos)) == len(videos) == 30
    assert not set(videos).intersection(split["train"] + split["dev"])
    p3 = select_rows(P3 / "expanded/full2017-external20/tables/per_video.csv", videos,
                     ("small", "base", "mask", "direct", "replay"))
    follow = select_rows(P3 / "followup/paired.csv", videos, ("direct", "replay", "mask_only"), "suffix")
    scores = {m: [] for m in METHODS}
    timing = {m: [] for m in METHODS}
    paired = []
    for video in videos:
        tr = json.loads((P4 / "val" / (video + ".json")).read_text())
        assert tr["video"] == video and tr["epoch"] == 36
        jf = {m: float(row["JF"]) for (v, m), row in p3.items() if v == video}
        jf["translator"] = tr["scores"]["translator"]
        jf["mask_only"] = float(follow[video, "mask_only"]["JF"])
        for m in ("direct", "replay", "mask"):
            assert math.isclose(jf[m], tr["scores"][m], abs_tol=1e-8)
        for m in ("replay", "direct"):
            assert math.isclose(jf[m], float(follow[video,m]["JF"]), abs_tol=1e-8)
        ms = {m: float(follow[video,m]["through_first_ms"]) for m in ("direct", "replay", "mask_only")}
        ms["translator"] = tr["switch_through_first"]["ms"]
        for m in METHODS:
            assert math.isfinite(jf[m]) and 0 <= jf[m] <= 100
            scores[m].append(jf[m])
            if m in ms:
                timing[m].append(ms[m])
            paired.append(dict(video=video, method=m, JF=jf[m], through_first_ms=ms.get(m, "")))
    with (OUT / "davis_t5_paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=paired[0])
        writer.writeheader()
        writer.writerows(paired)

    print("| 방법 | 평균 J&F | Translator − 해당 방법 [95% 구간] | Translator 우세 영상 | 첫 출력 중앙값 |")
    print("|---|---:|---:|---:|---:|")
    for m, label in METHODS.items():
        delta = [a-b for a,b in zip(scores["translator"], scores[m])]
        lo, hi = interval(delta)
        diff = f"{mean(delta):+.2f} [{lo:+.2f}, {hi:+.2f}]" if m != "translator" else "—"
        wins = f"{sum(x > 0 for x in delta)}/30" if m != "translator" else "—"
        ms = f"{median(timing[m]):.2f} ms" if timing[m] else "—"
        print(f"| {label} | {mean(scores[m]):.2f} | {diff} | {wins} | {ms} |")
    print()
    print("직전 마스크 재시작 대비 J&F 차이가 가장 큰 하락 및 상승 사례")
    print()
    delta = sorted((a-b,v) for a,b,v in zip(scores["translator"], scores["mask_only"], videos))
    for d,v in delta[:2] + delta[-2:]:
        print(f"- {v} ({d:+.2f}점)")


if __name__ == "__main__":
    main()
