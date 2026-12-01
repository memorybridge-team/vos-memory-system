"""Join native models, DAVIS v1 and the two new checkpoints on matching masks."""
from collections import Counter, defaultdict
import csv
from statistics import fmean

import numpy as np

from build_manifest import HERE, digest, write_json
from report_full_validation import CHECKPOINT_DIRS, OUT, read

OUTPUT = OUT / "baselines"
DISPLAY = {"small": "기존 Cutie Small 단독", "base": "기존 Cutie Base 단독",
           "davis_v1": "기존 DAVIS 학습 Translator", "40": "논문 분할 Translator · 40 epoch",
           "64": "논문 분할 Translator · 64 epoch"}
BASELINES = ("small", "base", "davis_v1")


def video_metrics(frames, methods):
    scores = {m: defaultdict(list) for m in methods}
    for frame in frames:
        assert set(frame["scores"]) == set(methods) == set(frame["label_hash"])
        for method, fields in frame["scores"].items():
            for obj, jf in fields.items():
                assert len(jf) == 2 and all(0 <= x <= 1 for x in jf)
                scores[method][obj].append(jf)
    metrics = {}
    for method, objects in scores.items():
        j, f = (100*fmean(fmean(v[i] for v in values) for values in objects.values())
                for i in (0,1))
        metrics[method] = dict(J=j, F=f, JF=(j+f)/2)
    return metrics


def comparison(rows, method, baseline):
    array = np.array([r[method+"_JF"] - r[baseline+"_JF"] for r in rows])
    rng = np.random.default_rng(20261201)
    lo,hi = np.quantile(rng.choice(array,size=(10000,len(array))).mean(1),[.025,.975])
    return dict(delta=float(array.mean()), low95=float(lo), high95=float(hi),
                wins=int((array>1e-7).sum()), losses=int((array<-1e-7).sum()))


def main():
    plan_path = OUT / "plan.json"
    plan = read(plan_path)
    plan_sha = digest(plan_path)
    src = digest(HERE/"validate_all_baselines.py")
    new_src = digest(HERE/"validate_all.py")
    assert plan["manifest_sha256"] == digest(HERE/"manifest.json")
    assert all(digest(path/"best.pt")==plan["checkpoints"][method] for method,path in CHECKPOINT_DIRS.items())
    assert len(list((OUTPUT/"raw").glob("*.json")))==len(plan["cases"])==306
    original_scores = read(OUT/"summary.json")["sets"]
    weights = None
    rows = []
    pilot_diff = Counter()
    pilot_total = Counter()
    pilot_max_jf_change = defaultdict(float)
    pilot_cases = {(r["dataset"],r["video"]) for r in read(HERE/"cut_plan.json")}
    for case in plan["cases"]:
        ds, video = case["dataset"],case["video"]
        name = f"{ds}-{video}"
        baseline = read(OUTPUT/"raw"/f"{name}.json")
        trained = read(OUT/"raw"/f"{name}.json")
        sig = dict(plan=plan_sha, dataset=ds, video=video)
        assert trained["signature"] == dict(version=new_src, **sig)
        if weights is None:
            weights = baseline["signature"]["weights"]
            assert set(weights) == set(BASELINES)
        assert baseline["signature"] == dict(version=src, weights=weights, **sig)
        older, newer = baseline["frames"], trained["frames"]
        assert [r["t"] for r in older] == [r["t"] for r in newer] == case["scoring_frames"]
        ends = {obj:end for obj,end in case["score_end"].items()}
        for old,new in zip(older,newer):
            assert old["frame"]==new["frame"] and old["present"]==new["present"]
            ids = {obj for obj, end in ends.items() if end >= new["t"]}
            assert all(set(x)==ids for x in (*old["scores"].values(), *new["scores"].values()))
        metrics = video_metrics(older,BASELINES) | video_metrics(newer,tuple(CHECKPOINT_DIRS))
        if (ds,video) in pilot_cases:
            for m in BASELINES:
                ref = read(HERE/"validation_rollouts"/f"{name}-{m}.json")["frames"]
                assert len(ref)==len(older)
                for old,r in zip(older,ref):
                    assert old["t"]==r["t"] and old["frame"]==r["frame"]
                    pilot_total[m] += 1
                    pilot_diff[m] += old["label_hash"][m]!=r["label_hash"]
                old_jf=100*fmean(fmean(fmean(jf) for jf in fr["scores"].values()) for fr in ref)
                pilot_max_jf_change[m]=max(pilot_max_jf_change[m],abs(metrics[m]["JF"]-old_jf))
        rows.append(dict(dataset=ds,video=video,cut=case["cut"],frames=len(older),objects=len(ends),
                         **{f"{method}_{key}": p for method,values in metrics.items() for key,p in values.items()}))
    assert Counter(r["dataset"] for r in rows) == {"MOSEv2":166,"LVOSv2":140}
    assert sum(r["frames"] for r in rows)==40722 and sum(r["objects"] for r in rows)==573
    groups={}
    for ds in ("MOSEv2","LVOSv2"):
        matched=[r for r in rows if r["dataset"]==ds]
        means={m:{key:fmean(r[f"{m}_{key}"] for r in matched) for key in ("J","F","JF")} for m in DISPLAY}
        assert all(abs(means[m]["JF"]-original_scores[ds]["all"][f"e{m}_JF"])<1e-10 for m in CHECKPOINT_DIRS)
        groups[ds]=dict(videos=len(matched),means=means,
                        paired={m:{b:comparison(matched,m,b) for b in BASELINES} for m in CHECKPOINT_DIRS})
    with (OUTPUT/"per_video.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_json(OUTPUT/"summary.json",dict(datasets=groups, plan_sha256=plan_sha, baseline_sha256=weights,
        checkpoint_sha256=plan["checkpoints"],pilot_hash_comparisons=dict(pilot_total),pilot_hash_mismatches=dict(pilot_diff),
        pilot_max_video_JF_change=dict(pilot_max_jf_change)))
    lines=["# Cutie 기존 모델과 새 Translator의 검증 비교","",
           "MOSEv2 166편과 LVOSv2 140편에서 같은 RGB·초기 마스크·채점 구간을 사용했다. "
           "Small·Base 단독 모델은 각자의 상태로 영상을 처음부터 처리했다. 기존 DAVIS 학습 Translator와 논문 분할로 "
           "학습한 두 Translator는 같은 전환 시점에 Small 상태를 전달받아 Base로 추적을 이어갔다. "
           "점수는 세 전환 모델과 두 단독 모델 모두 전환 이후의 동일 프레임과 객체에서 계산했다. [전환·채점 설정](../결과.md)",
           "", "| 방법 | MOSEv2 J&F · 166편 | LVOSv2 J&F · 140편 |", "|---|---:|---:|"]
    for m,name in DISPLAY.items():
        a,b=(groups[ds]["means"][m]["JF"] for ds in groups)
        lines.append(f"| {name} | {a:.2f} | {b:.2f} |")
    lines+=["","| 차이 | MOSEv2 [95% 구간] | LVOSv2 [95% 구간] |","|---|---:|---:|"]
    for m in CHECKPOINT_DIRS:
        for comparator in ("davis_v1","small","base"):
            def interval(ds):
                r=groups[ds]["paired"][m][comparator]
                return f"{r['delta']:+.2f} [{r['low95']:+.2f}, {r['high95']:+.2f}]"
            lines.append(f"| {m} epoch − {DISPLAY[comparator]} | {interval('MOSEv2')} | {interval('LVOSv2')} |")
    lines+=["","40 epoch가 기존 DAVIS Translator를 앞선 정도는 MOSEv2 +1.74점, LVOSv2 +0.70점이었다. "
            "MOSEv2의 95% 구간은 0보다 높았고 LVOSv2의 구간에는 0이 포함됐다. "
            "40 epoch의 평균은 MOSEv2에서 Small 단독보다 낮고, LVOSv2에서 Small 단독과 가까웠다. "
            "Base 단독은 두 분할에서 평균이 가장 높았다.",
            "", "각 영상에서 객체·프레임 점수를 집계한 뒤 영상에 같은 가중치를 주었다. 두 방법의 차이를 영상 단위로 "
            "10,000회 짝지어 복원추출해 비교별 95% 구간을 계산했다. 차이는 반올림 전 점수로 계산했다. "
            "306편은 두 새 모델의 메모리 재구성 검증에 쓰였다.",
            "", "기존 8편의 라벨 해시 대조 건수는 " +
            ", ".join(f"{DISPLAY[m]} {pilot_diff[m]}/{pilot_total[m]}건 불일치" for m in BASELINES)+
            f"였다. 기존과 이번 집계의 영상별 J&F 절대 차이는 최대 {max(pilot_max_jf_change.values()):.6f}점이었다.",
            "", "[영상별 J·F·J&F](per_video.csv) · [집계 원본](summary.json) · [기존 모델의 프레임별 결과](raw/)"]
    (OUTPUT/"결과.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
