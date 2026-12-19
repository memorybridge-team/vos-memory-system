import json, math, random, sys
from pathlib import Path
from statistics import mean
root=Path(__file__).resolve().parent
cohorts=json.loads((root/"cohorts.json").read_text())
ref=root.parent/"six-direction-jf-full.vzL8SW"/"runs/unseen"
results={}
for group in (("paper-puma",) if "--puma" in sys.argv else ("paper-puma","full-m3")):
    expected={(e["video"],e["object"]):e for e in cohorts[group]["cases"]}
    rows={}
    seen=set()
    for p in sorted((root/"runs/unseen"/group/"tiny-to-large/cases").glob("*.json")):
        c=json.loads(p.read_text())
        old=json.loads((ref/group/"tiny-to-large/cases"/p.name).read_text())
        key=c["video"],c["object"]
        e=expected[key]
        assert key not in seen and all(c[k]==old[k]==e[k] for k in ("video","object","start","end"))
        seen.add(key)
        assert set(c["switches"])==set(e["switches"])
        for sw,m in c["switches"].items():
            o=old["switches"][sw]
            assert m["switch"]==o["switch"]==e["switches"][sw]
            a,b,lv=m["state_only"],m["state_dice"],o["original_last_visible"]
            assert a["n"]==b["n"]==lv["n"]>0
            triple=tuple(100*t["JF"] for t in (a,b,lv))
            assert all(math.isfinite(v) for v in triple)
            rows.setdefault(sw,{}).setdefault(c["video"],[]).append(triple)
    assert seen==set(expected)
    results[group]={}
    for sw,by_video in rows.items():
        clusters=list(by_video.values())
        a,b,lv=map(mean,zip(*(row for g in clusters for row in g)))
        rng=random.Random(7)
        boot=sorted(mean(row[1]-row[0] for g in rng.choices(clusters,k=len(clusters)) for row in g) for _ in range(5000))
        results[group][sw]=dict(videos=len(clusters),cases=len(seen),state_only=a,state_dice=b,original_last_visible=lv,delta=b-a,ci95=[boot[124],boot[4874]],gap_before=lv-a,gap_after=lv-b)
    (root/(group+"-comparison.json")).write_text(json.dumps(results[group],indent=2))
if "--puma" not in sys.argv:
    (root/"comparison.json").write_text(json.dumps(results,indent=2))
