"""Validate complete matched external cases and emit video-clustered comparisons."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

HERE = Path(__file__).resolve().parent
METHODS = ("small","base","direct","translator","mask_only","mask","replay")
NAMES = ("Small only","Base only","Direct copy","Translator","Last mask","First + last visible","Full replay")
CHECKPOINT = "15a1a4b9a19282230fce81402436ee92a48968b72f155ac4a5aff9a31bdb3b8a"


def read(p):
    return json.loads(p.read_text())


def write(name,rows):
    with (HERE/name).open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)


def metrics(frames):
    vals=np.asarray([list(f["scores"].values()) for f in frames], dtype=float)
    assert np.isfinite(vals).all() and vals.min()>=0 and vals.max()<=1
    j,f=100*vals.mean(axis=(0,1))
    return float(j),float(f),float((j+f)/2)


def observation_groups(frames, prefix, ids):
    """Describe observed post-switch time, object count and visibility on supplied frames."""
    groups = defaultdict(list)
    previous = set(prefix["present"])
    for offset, frame in enumerate(frames, start=1):
        present = set(frame["present"])
        assert present.issubset(ids)
        values = frame["scores"]
        frame_jf = 100 * mean(mean(score) for score in values.values())
        window = "1-5" if offset <= 5 else "6-20" if offset <= 20 else "21-100" if offset <= 100 else "101+"
        groups["offset", window].append(frame_jf)
        groups["object_count", "one" if len(ids) == 1 else "multiple"].append(frame_jf)
        for obj in ids:
            state = "absent" if obj not in present else "reappeared" if obj not in previous else "visible_continuing"
            groups["visibility", state].append(100 * mean(values[str(obj)]))
        previous = present
    return groups


def main(tables_only=False):
    manifest=read(HERE/"candidates.json")
    version=hashlib.sha256(b"".join((HERE/f).read_bytes() for f in ["external.py","pipeline.py","candidates.json","run.sh"])).hexdigest()
    per_case=[]; deltas=[]; curve=defaultdict(list)
    observed=defaultdict(lambda: defaultdict(list))
    total=0
    for ds in ("lvos","m3vos"):
        for row in manifest[ds]["cases"]:
            n,ids,video=row["n"],row["ids"],row["video"]
            folder=HERE/"external_raw"/ds/video
            def checked(cut,m):
                k=m if not cut else f"t{cut}_{m}"
                d=read(folder/(k+".json"))
                assert d["signature"]==dict(version=version,checkpoint=CHECKPOINT,video=video,
                                              dataset=ds,cut=cut,method=m,n=n,ids=ids)
                fs=d["frames"]
                assert [f["t"] for f in fs]==list(range(cut+1 if cut else 0,n))
                assert all(set(map(int,f["scores"]))==set(ids) for f in fs)
                if m in ("small","base","translator","direct","mask_only"):
                    assert d["historical_rgb"]==0
                elif m=="replay":
                    assert d["historical_rgb"]==cut+1
                assert d["seconds"]>0
                return d
            natives={m:checked(0,m) for m in ("base","small")}
            total+=2
            for pct,cut in zip((25,50,75),row["cuts"]):
                case={}
                for m in METHODS:
                    if m in natives:
                        d=natives[m]
                        suffix=d["frames"][cut+1:]
                        whole=d["frames"][1:]
                    else:
                        d=checked(cut,m); total+=1
                        suffix=d["frames"]
                        whole=natives["small"]["frames"][1:cut+1]+suffix
                    assert len(whole)==n-1 and len(suffix)==n-cut-1
                    if m=="replay":
                        assert [f["label_hash"] for f in suffix]==[f["label_hash"] for f in natives["base"]["frames"][cut+1:]]
                    assert all((fr["frame"],fr["present"])==(ref["frame"],ref["present"])
                               for fr,ref in zip(suffix,natives["base"]["frames"][cut+1:]))
                    for (axis,level), values in observation_groups(suffix,natives["base"]["frames"][cut],ids).items():
                        observed[ds,m,axis,level][video].append((mean(values),len(values)))
                    j,f,jf=metrics(suffix)
                    _,_,w=metrics(whole)
                    first=metrics(suffix[:1])[2]
                    for offset,fr in enumerate(suffix[:21]):
                        curve[ds,pct,m,offset+1].append(metrics([fr])[2])
                    case[m]=jf
                    per_case.append(dict(dataset=ds,video=video,pct=pct,cut=cut,method=m,objects=len(ids),
                                         n=n,seconds=d["seconds"],fps=n/d["seconds"],peak_MiB=d["peak_bytes"]/2**20,
                                         extra_MiB=d["extra_peak_bytes"]/2**20,historical_rgb=d["historical_rgb"],
                                         suffix_J=j,suffix_F=f,suffix_JF=jf,first_JF=first,whole_JF=w))
                for m in METHODS:
                    deltas.append(dict(dataset=ds,video=video,pct=pct,baseline=m,delta=case["translator"]-case[m]))
    assert total==680 and len(per_case)==840
    write("external_per_case.csv",per_case)
    curves=[dict(dataset=ds,pct=p,method=m,offset=i,video_count=len(a),JF=mean(a))
            for (ds,p,m,i),a in sorted(curve.items())]
    write("external_curve.csv",curves)
    strata=[]
    for (ds,m,axis,level), by_video in sorted(observed.items()):
        strata.append(dict(dataset=ds,method=m,axis=axis,level=level,videos=len(by_video),
                           cuts=sum(map(len,by_video.values())),
                           observations_with_cut_reuse=sum(n for cuts in by_video.values() for _,n in cuts),
                           JF=mean(mean(v for v,_ in cuts) for cuts in by_video.values())))
    write("external_observations.csv",strata)
    summary=[]
    for ds in ("lvos","m3vos"):
        for pct in (25,50,75,0):
            for m in METHODS:
                rows=[r for r in per_case if r["dataset"]==ds and r["method"]==m and (not pct or r["pct"]==pct)]
                by_video=defaultdict(list)
                for r in deltas:
                    if r["dataset"]==ds and r["baseline"]==m and (not pct or r["pct"]==pct):
                        by_video[r["video"]].append(r["delta"])
                a=np.asarray([mean(v) for k,v in sorted(by_video.items())])
                assert len(a)==20
                rng=np.random.default_rng(20261130)
                lo,hi=np.quantile(rng.choice(a,(10000,len(a))).mean(1),[.025,.975])
                summary.append(dict(dataset=ds,pct=pct,method=m,videos=len(a),cases=len(rows),
                                    **{k:mean(r[k] for r in rows) for k in ("suffix_J","suffix_F","suffix_JF","whole_JF","first_JF")},
                                    object_suffix_JF=sum(r["objects"]*r["suffix_JF"] for r in rows)/sum(r["objects"] for r in rows),
                                    delta_vs_baseline=float(a.mean()),lo95=lo,hi95=hi,wins=int((a>0).sum()),
                                    fps=sum(r["n"] for r in rows)/sum(r["seconds"] for r in rows),
                                    median_peak_MiB=median(r["peak_MiB"] for r in rows)))
    write("external_summary.csv",summary)
    if tables_only:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for col,ds in enumerate(("lvos","m3vos")):
        for m,label in zip(METHODS,NAMES):
            values=[r for r in summary if r["dataset"]==ds and r["pct"] and r["method"]==m]
            for ax,field in zip(axes[:,col],("suffix_JF","fps")):
                ax.plot([r["pct"] for r in values],[r[field] for r in values],marker="o",
                        label=label,linewidth=2.5 if m=="translator" else 1.2)
        axes[0,col].set_title({"m3vos":"M3VOS","lvos":"LVOSv2"}[ds])
        for ax in axes[:,col]:
            ax.set_xticks([25,50,75]); ax.spines[["top","right"]].set_visible(False)
        axes[1,col].set_xlabel("Switch point (% of supplied frames)")
    axes[0,0].set_ylabel("Post-switch J&F (video mean)")
    axes[1,0].set_ylabel("Whole-video throughput (frames/s)")
    axes[0,1].legend(fontsize=8,ncols=2)
    fig.savefig(HERE/"external_comparison.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--tables-only",action="store_true",help="Validate all runs and generate CSVs without rendering the plot.")
    main(parser.parse_args().tables_only)
