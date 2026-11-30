"""Audit the final DAVIS runs and build tables and figures. Requires matplotlib."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = {"small":"Small only", "base":"Base only", "direct":"Direct copy", "mask_only":"Last mask",
         "translator":"Translator", "mask":"First + last visible", "replay":"Full replay"}


def read(p):
    return json.loads(p.read_text())


def write_csv(name, rows):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def jf(frame):
    return 100 * mean(mean(x) for x in frame["scores"].values())


def contrast(values):
    a = np.asarray(values)
    rng = np.random.default_rng(20261130)
    return np.quantile(rng.choice(a,size=(10000,len(a)),replace=True).mean(1), [.025,.975]).tolist()


def report(full, follow):
    videos = sorted(read(HERE.parent.parent / "P4/translator-fifo-v1/split.json")["official_val"])
    assert len(videos) == 30 and len(set(videos)) == 30
    per_video, stages, rep, quality, curve = [], [], [], {}, defaultdict(list)
    checkpoint = "15a1a4b9a19282230fce81402436ee92a48968b72f155ac4a5aff9a31bdb3b8a"
    checksum = hashlib.sha256((HERE / "pipeline.py").read_bytes()).hexdigest()
    for video in videos:
        cost = read(HERE / "raw/d17-val" / video / "t5.json")
        diagnostic = read(HERE / "diagnostics" / (video+".json"))
        timing = read(HERE.parent / "timing" / (video+".json"))
        sig = cost["signature"]
        assert sig["cut"] == 5 and sig["repeats"] == 3 and sig["row"]["video"] == video
        assert sig["code"] == checksum and sig["checkpoint"] == diagnostic["checkpoint"] == checkpoint == timing["checkpoint"]
        assert diagnostic["cut"] == 5 and diagnostic["video"] == video
        quality[video] = {}
        assert set(cost["measurements"]) == set(NAMES)
        for method in NAMES:
            if method == "translator":
                path = HERE.parent / "raw/d17-val" / video / "t5.json"
            else:
                parent = follow if method == "mask_only" else full
                path = parent / "results/d17-val" / video / "t5" / (method+".json")
            fs = read(path)["frames"]
            ids = sig["row"]["ids"]
            n = sig["row"]["n"]
            assert [f["t"] for f in fs] == list(range(6,n))
            assert all(set(map(int,f["scores"])) == set(ids) for f in fs)
            prefix = diagnostic["prefix"]["base" if method == "base" else "small"]
            assert [f["t"] for f in prefix] == list(range(1,6))
            quality[video][method] = mean(map(jf,fs))
            trials = cost["measurements"][method]
            assert len(trials) == 3 and all(t["seconds"] > 0 for t in trials)
            assert cost["matched_previous_last"][method] and cost["end_hash"][method] == fs[-1]["label_hash"]
            expected_reads = {"replay":6,"mask":timing["historical_mask_frames"]}.get(method,0)
            assert all(t["history_rgb"] == expected_reads for t in trials)
            seq = [jf(f) for f in fs]
            for offset,x in enumerate(seq[:21]):
                curve[method,offset].append(x)
            switch = timing["trials"].get(method,[])
            per_video.append(dict(video=video, method=method, objects=len(ids), frames=n,
                                  seconds=median(t["seconds"] for t in trials),
                                  peak_MiB=median(t["peak_bytes"] for t in trials)/2**20,
                                  extra_peak_MiB=median(t["extra_peak_bytes"] for t in trials)/2**20,
                                  switch_ms=median(t["ms"] for t in switch) if switch else None,
                                  whole_JF=mean(map(jf,prefix+fs)), suffix_JF=mean(seq),
                                  suffix_J=100*mean(mean(x[0] for x in f["scores"].values()) for f in fs),
                                  suffix_F=100*mean(mean(x[1] for x in f["scores"].values()) for f in fs),
                                  matched_prior_last=cost["matched_previous_last"][method]))
        for m,stats in diagnostic["offline"].items():
            grouped=defaultdict(list)
            for k,val in stats.items():
                if k == "readout": field=k
                else: field=k.split("/")[1].split(".")[0]
                grouped[field].append(val)
            for field,items in grouped.items():
                rep.append(dict(video=video,method=m,field=field,**{
                    metric:mean(v[metric] for v in items if v[metric] is not None)
                    for metric in ("mse","cosine","r2")}))
        samples = diagnostic["stages"]
        assert len(samples)==3
        stages.append(dict(video=video, snapshot_MiB=diagnostic["snapshot_bytes"]/2**20,
                           **{k+"_ms":median(s[k]["ms"] for s in samples) for k in ("extract","inject","translate")}))
    write_csv("davis_per_video.csv",per_video)
    write_csv("davis_stages.csv",stages)
    write_csv("davis_representation.csv",rep)
    groups = []
    for method in ("direct", "translator"):
        for field in ("key", "log_shrinkage", "value", "readout"):
            vals = [r for r in rep if r["method"] == method and r["field"] == field]
            assert len(vals) == len(videos)
            groups.append(dict(method=method,field=field,**{
                "mean_"+k:mean(r[k] for r in vals) for k in ("mse","r2","cosine")}))
    write_csv("davis_representation_summary.csv",groups)
    summary=[]
    for method in NAMES:
        a=[r for r in per_video if r["method"]==method]
        delta=[quality[v]["translator"]-quality[v][method] for v in videos]
        lo,hi=contrast(delta)
        sw=[r["switch_ms"] for r in a if r["switch_ms"] is not None]
        summary.append(dict(method=method, videos=len(a), total_frames=sum(r["frames"] for r in a),
                            mean_whole_JF=mean(r["whole_JF"] for r in a),
                            mean_suffix_J=mean(r["suffix_J"] for r in a),mean_suffix_F=mean(r["suffix_F"] for r in a),
                            video_suffix_JF=mean(r["suffix_JF"] for r in a),
                            object_suffix_JF=sum(r["objects"]*r["suffix_JF"] for r in a)/sum(r["objects"] for r in a),
                            translator_delta=mean(delta),lo95=lo,hi95=hi,
                            total_seconds=sum(r["seconds"] for r in a),fps=sum(r["frames"] for r in a)/sum(r["seconds"] for r in a),
                            median_switch_ms=median(sw) if sw else None,
                            median_peak_MiB=median(r["peak_MiB"] for r in a),
                            median_extra_peak_MiB=median(r["extra_peak_MiB"] for r in a),
                            historical_last_agreements=sum(r["matched_prior_last"] for r in a)))
    write_csv("davis_summary.csv",summary)
    curves=[dict(method=m,after_cut=i+1,videos=len(curve[m,i]),JF=mean(curve[m,i])) for m in NAMES for i in range(21)]
    write_csv("davis_curve.csv",curves)
    fig,axes=plt.subplots(1,3,figsize=(14,5.4),layout="constrained")
    colors=["#136c68" if s["method"]=="translator" else "#667d94" for s in summary]
    for ax,field,label in zip(axes,["fps","median_peak_MiB","median_switch_ms"],
                             ["Whole-video throughput (frames/s)","Peak allocated GPU memory (MiB)","Warm switch through first output (ms)"]):
        sel=[(s,c) for s,c in zip(summary,colors) if s[field] is not None]
        bars=ax.barh([NAMES[s["method"]] for s,c in sel],[s[field] for s,c in sel],color=[c for s,c in sel])
        ax.invert_yaxis()
        ax.bar_label(bars,fmt="%.1f",padding=2)
        ax.set_xlim(0,max(s[field] for s,c in sel)*1.24)
        ax.set_xlabel(label)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("DAVIS 2017 val · 30 videos · switch after frame 5")
    fig.savefig(HERE / "davis_cost.png",dpi=150)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.6,4.8),layout="constrained")
    for m in ("small","base","mask","mask_only","direct","translator"):
        vals=[r for r in curves if r["method"]==m]
        ax.plot([r["after_cut"] for r in vals],[r["JF"] for r in vals],label=NAMES[m],
                linewidth=2.8 if m=="translator" else 1.4)
    ax.set(xlabel="Frames since switch",ylabel="Video-mean J&F",ylim=(0,100),xticks=[1,5,10,15,21])
    ax.legend(ncols=3,fontsize=9)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(HERE / "davis_quality.png",dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(4,4,figsize=(13,8),layout="constrained")
    for idx,(video,t) in enumerate((("pigs",6),("pigs",16),("drift-chicane",6),("drift-chicane",16))):
        for j,(key,label) in enumerate((("gt","Ground truth"),("direct","Direct copy"),
                                        ("translator","Translator"),("base","Base only"))):
            ax=axes[idx,j]
            ax.imshow(plt.imread(HERE / "examples" / f"{video}-t{t}-{key}.png"))
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if idx==0:
                ax.set_title(label)
            if j==0:
                ax.set_ylabel(f"{video}\nt={t}")
    fig.savefig(HERE / "davis_examples.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("full",type=Path)
    p.add_argument("follow",type=Path)
    args=p.parse_args()
    report(args.full,args.follow)
