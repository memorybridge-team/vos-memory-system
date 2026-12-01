"""Audit the complete paired rollouts and report video-level uncertainty."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from build_manifest import HERE, digest, write_json

OUT = HERE / "full_validation"
CHECKPOINT_DIRS = {"40": HERE, "64": HERE / "continuation"}
PILOT = {(r["dataset"],r["video"]) for r in json.loads((HERE/"cut_plan.json").read_text())}


def read(path):
    return json.loads(path.read_text())


def summarize(rows):
    scores = np.array([r["delta_JF"] for r in rows])
    rng = np.random.default_rng(20261201)
    low,high = np.quantile(rng.choice(scores,size=(10000,len(scores))).mean(axis=1),[.025,.975])
    return dict(videos=len(rows), e40_JF=fmean(r["e40_JF"] for r in rows), e64_JF=fmean(r["e64_JF"] for r in rows),
                delta_JF=float(scores.mean()), low95=float(low), high95=float(high),
                wins=int((scores>1e-7).sum()), losses=int((scores < -1e-7).sum()))


def main():
    plan_path = OUT / "plan.json"
    plan = read(plan_path)
    plan_sha = digest(plan_path)
    assert plan["manifest_sha256"] == digest(HERE/"manifest.json")
    program = digest(HERE/"validate_all.py")
    for key,path in CHECKPOINT_DIRS.items():
        assert digest(path/"best.pt") == plan["checkpoints"][key]
    rows = []
    pilot_hash_diffs = Counter()
    pilot_hash_counts = Counter()
    pilot_video_deltas = []
    present_counts = Counter()
    for r in plan["cases"]:
        ds,v = r["dataset"],r["video"]
        result = read(OUT/"raw"/f"{ds}-{v}.json")
        assert result["signature"] == dict(version=program,plan=plan_sha,dataset=ds,video=v)
        frames = result["frames"]
        ends = {int(obj):last for obj,last in r["score_end"].items()}
        assert [f["t"] for f in frames] == r["scoring_frames"]
        per_obj = {m:defaultdict(list) for m in CHECKPOINT_DIRS}
        is_pilot = (ds,v) in PILOT
        old = ({m:read(p/"validation_rollouts"/f"{ds}-{v}-paper_split.json")["frames"]
                for m,p in CHECKPOINT_DIRS.items()} if is_pilot else {})
        for i, fr in enumerate(frames):
            ids = {str(obj) for obj,end in ends.items() if fr["t"] <= end}
            assert set(map(str,fr["present"])).issubset(ids)
            present_counts[ds] += len(fr["present"])
            for m in CHECKPOINT_DIRS:
                values=fr["scores"][m]
                assert set(values)==ids and all(len(jf)==2 and 0<=jf[0]<=1 and 0<=jf[1]<=1 for jf in values.values())
                for obj,jf in values.items():
                    per_obj[m][obj].append(jf)
                if is_pilot:
                    assert fr["t"] == old[m][i]["t"] and fr["frame"] == old[m][i]["frame"]
                    pilot_hash_counts[m] += 1
                    pilot_hash_diffs[m] += fr["label_hash"][m] != old[m][i]["label_hash"]
        if is_pilot:
            assert all(len(x)==len(frames) for x in old.values())
        metrics={}
        for m,objs in per_obj.items():
            assert set(map(int,objs))==set(ends)
            for j, name in enumerate(("J","F")):
                metrics[f"e{m}_{name}"]=100*fmean(fmean(jf[j] for jf in a) for a in objs.values())
            metrics[f"e{m}_JF"]=fmean(metrics[f"e{m}_{name}"] for name in ("J","F"))
            if is_pilot:
                old_jf=100*fmean(fmean(fmean(pair) for pair in fr["scores"].values()) for fr in old[m])
                pilot_video_deltas.append(abs(metrics[f"e{m}_JF"]-old_jf))
        rows.append(dict(dataset=ds,video=v,pilot=is_pilot,objects=len(ends),frames=len(frames),
                         requested_cut=r["requested_cut"],cut=r["cut"],n=r["n"],**metrics,
                         delta_JF=metrics["e64_JF"]-metrics["e40_JF"]))
    assert len(rows)==len(list((OUT/"raw").glob("*.json")))==306
    assert Counter(r["dataset"] for r in rows)=={"MOSEv2":166,"LVOSv2":140}
    assert sum(r["pilot"] for r in rows)==8
    with (OUT/"per_video.csv").open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
    sections={}
    for ds in ("MOSEv2","LVOSv2"):
        group=[r for r in rows if r["dataset"]==ds]
        sections[ds]={"all":summarize(group),"new":summarize([r for r in group if not r["pilot"]])}
    shift=[r for r in rows if r["cut"]!=r["requested_cut"]]
    write_json(OUT/"summary.json",dict(sets=sections, checkpoint_sha256=plan["checkpoints"],
        pilot_hash_counts=dict(pilot_hash_counts), pilot_hash_diffs=dict(pilot_hash_diffs),
        max_pilot_video_JF_change=max(pilot_video_deltas),
        shifted_cuts=shift, scoring_frames=sum(r["frames"] for r in rows),
        scored_objects=sum(r["objects"] for r in rows),visible_object_frames=dict(present_counts)))
    lines=["# 40·64 epoch 체크포인트의 전체 검증 영상 비교","",
           "메모리 재구성으로 체크포인트를 선택할 때 사용한 MOSEv2 166편과 LVOSv2 140편에서 "
           "동일한 Small 상태를 두 버전의 Translator에 전달했다. 각 영상의 50% 지점 다음 프레임부터 "
           "주석이 제공된 범위에서 분할 품질을 계산했다. 늦게 등장하는 객체는 원래 검증 계획의 첫 마스크에서 추가했고, "
           "주 지표는 전환 시점까지 등록돼 있었고 이후 채점할 수 있는 객체를 포함한다. LVOSv2 객체별 공식 종료점을 적용했다. "
           "공식 대상 중 LVOSv2 `bxjTooAn`의 객체 5는 중간 전환보다 늦게 등장해 비교 대상에서 제외했다.",
           "", "| 평가 범위 | 영상 | 40 epoch J&F | 64 epoch J&F | 차이 [95% 구간] | 개선 / 하락 영상 |",
           "|---|---:|---:|---:|---:|---:|"]
    for ds,configs in sections.items():
        for key,a in configs.items():
            name=ds if key=="all" else ds+" · 기존 4편 제외"
            lines.append(f"| {name} | {a['videos']} | {a['e40_JF']:.2f} | {a['e64_JF']:.2f} | "
                         f"{a['delta_JF']:+.2f} [{a['low95']:+.2f}, {a['high95']:+.2f}] | {a['wins']} / {a['losses']} |")
    lines+=["","기존 MOSEv2 4편에서는 64 epoch가 −13.23점이었고, 나머지 162편에서는 −0.47점이었다. "
            "306편에서 두 데이터셋의 평균은 40 epoch가 조금 높았으며, 두 영상 단위 95% 구간에 0이 포함됐다. "
            "64 epoch의 더 높은 메모리 재구성 R²에 대응하는 분할 품질 개선은 관찰되지 않았다.",
            "", "객체별 J와 F를 각 채점 구간에서 평균하고, 객체와 영상을 각각 균등 집계했다. "
            "일시적으로 객체가 보이지 않는 주석 프레임도 채점했다. 구간은 두 모델의 영상별 차이를 짝지어 "
            "영상 단위로 10,000번 복원추출해 계산했다. 차이는 반올림 전 점수로 계산했다. "
            "이 영상들은 체크포인트를 고른 검증 분할에 속한다.",
            "",f"총 {sum(r['frames'] for r in rows):,}개 영상·프레임과 {sum(r['objects'] for r in rows)}개 영상·객체를 두 체크포인트에서 비교했다."]
    for r in shift:
        lines+=["",f"LVOSv2 `{r['video']}`의 최초 대상 프롬프트가 중간 시점보다 늦어 "
                f"전환 인덱스를 {r['requested_cut']}에서 {r['cut']}(프롬프트 입력 직후)로 조정했다."]
    lines+=["",f"기존 8편의 원자료와 라벨 해시를 대조했다. 두 체크포인트에서 각각 "
            f"{pilot_hash_diffs['40']}/{pilot_hash_counts['40']}개, {pilot_hash_diffs['64']}/{pilot_hash_counts['64']}개가 달랐다. "
            f"기존과 이번 집계의 영상별 J&F 절대 차이 최댓값은 {max(pilot_video_deltas):.6f}점이다.",
            "", "[영상별 결과](per_video.csv) · [검증 요약](summary.json) · [고정 목록과 채점 구간](plan.json) · [프레임별 원자료](raw/)"]
    (OUT/"결과.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
