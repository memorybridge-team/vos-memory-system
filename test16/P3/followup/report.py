"""Summarize matched video-level contrasts, never pooling train and validation."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from experiment import METHODS, OUT, PREV


def write_csv(path,rows):
    with path.open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    rng=np.random.default_rng(20261129)
    rows=[]
    groups=defaultdict(lambda:defaultdict(list))
    for r in json.loads((OUT/"plan.json").read_text()):
        ds,v=r["dataset"],r["video"]
        for cut in r["cuts"]:
            results={}
            for m in METHODS:
                p=OUT/"results"/ds/v/f"t{cut}"/(m+".json")
                results[m]=json.loads(p.read_text())
                fs=results[m]["frames"]
                assert [f["t"] for f in fs]==list(range(cut+1,r["n"]))
                assert all(set(f["scores"])=={str(i) for i in r["ids"]} for f in fs)
                if cut in (4,5) and m in ("replay","direct"):
                    prev=json.loads((PREV/"results"/ds/v/f"t{cut}"/(m+".json")).read_text())
                    assert [f["label_hash"] for f in fs]==[f["label_hash"] for f in prev["frames"]]
            for m in ("kv","kv_sensory","anchor_repeat","address_only","values_only"):
                assert results[m]["frames"][0]["label_hash"]==results["mask_only"]["frames"][0]["label_hash"]
            windows={"first":[0],"suffix":range(r["n"]-cut-1),"free_suffix":range(1,r["n"]-cut-1)}
            e=r["event"]
            if e and e["cut"]==cut:
                offset=e["returns"]-cut-1
                windows["reappearance"]=range(offset,offset+5)
            for window,idx in windows.items():
                scores={}
                for m,data in results.items():
                    values=[]
                    for i in idx:
                        s=data["frames"][i]["scores"]
                        values.append(np.mean(s[str(e["object"])]) if window=="reappearance" else np.mean(list(s.values())))
                    scores[m]=100*float(np.mean(values))
                for m,value in scores.items():
                    diff=value-scores["mask_only"]
                    rows.append(dict(dataset=ds,video=v,cut=cut,window=window,method=m,JF=value,
                                     delta_vs_mask=diff,through_first_ms=results[m]["through_first_ms"]))
                    groups[ds,window,m][v].append(diff)
    table=[]
    for (ds,window,m),videos in sorted(groups.items()):
        a=np.array([np.mean(values) for values in videos.values()])
        means=rng.choice(a,size=(10000,len(a)),replace=True).mean(axis=1)
        lo,hi=np.percentile(means,[2.5,97.5])
        table.append(dict(dataset=ds,window=window,method=m,videos=len(a),mean_delta=a.mean(),lo95=lo,hi95=hi))
    write_csv(OUT/"paired.csv",rows)
    write_csv(OUT/"video_bootstrap.csv",table)
    lines=["# 과거 RGB 재생 없는 메모리 전송 결과","",
           "주 비교는 첫 입력 프레임 다음부터 마지막까지의 J&F 차이(kv − mask_only)다. 같은 영상의 컷을 먼저 평균했다.","",
           "| 분할 | 영상 수 | J&F 차이 | 영상별 부트스트랩 95% 구간 |",
           "| --- | ---: | ---: | ---: |"]
    for t in table:
        if t["method"]=="kv" and t["window"]=="free_suffix":
            lines.append(f"| {t['dataset']} | {t['videos']} | {t['mean_delta']:+.2f} | [{t['lo95']:+.2f}, {t['hi95']:+.2f}] |")
    lines.extend(["","[영상별 품질 및 전환 지연](paired.csv) · [시점별·재등장별 차이](video_bootstrap.csv)"])
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
