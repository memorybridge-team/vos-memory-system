"""Match raw controls and aggregate J&F with a paired video bootstrap."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import fmean
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from report_mose_diagnosis import interval, per_video, read, sha

FULL = OUT.parent/"full_validation"
METHODS = ("copy","zero","learned","small","base")
NAMES = dict(copy="sensory 직접 복사",zero="sensory 0 초기화",learned="학습한 sensory 1×1 변환",
             small="Cutie Small 단독",base="Cutie Base 단독")


def main():
    plan = read(FULL/"plan.json")
    rows = plan["cases"]
    assert len(rows)==306 and len(list((OUT/"raw").glob("*.json")))==len(rows)
    train = read(OUT/"training.json")
    checkpoint = sha(OUT/"sensory.pt")
    assert train["checkpoint_sha256"]==checkpoint
    version = dict(plan=sha(FULL/"plan.json"),program=sha(OUT/"evaluate_sensory.py"),
                   kv=plan["checkpoints"]["40"],sensory=checkpoint,module=sha(OUT/"sensory_model.py"))
    metrics = []
    audit = defaultdict(Counter)
    maxdiff = defaultdict(float)
    for row in rows:
        ds,vid=row["dataset"],row["video"]
        name=ds+"-"+vid+".json"
        data=read(OUT/"raw"/name)
        assert data["signature"]==dict(**version,dataset=ds,video=vid)
        fresh=data["frames"]
        archived=read(FULL/"raw"/name)["frames"]
        native=read(FULL/"baselines/raw"/name)["frames"]
        reset=read(FULL/"mose_state_diagnosis/reset"/(vid+".json"))["frames"] if ds=="MOSEv2" else None
        assert len(fresh)==len(archived)==len(native)==len(row["scoring_frames"])
        if reset is not None:
            assert len(fresh)==len(reset)
        assert fresh[0]["t"]==row["cut"]+1
        for i,(a,b,c,t) in enumerate(zip(fresh,archived,native,row["scoring_frames"])):
            assert a["t"]==b["t"]==c["t"]==t and a["frame"]==b["frame"]==c["frame"]
            assert a["present"]==b["present"]==c["present"]
            eligible={o for o,end in row["score_end"].items() if t<=end}
            assert set(a["scores"])==set(a["label_hash"])==set(METHODS[:3])
            assert all(set(fields)==eligible for f in (a,b,c) for fields in f["scores"].values())
            audit[ds]["copy_hash_mismatch"] += a["label_hash"]["copy"]!=b["label_hash"]["40"]
            if reset is not None:
                assert (a["t"],a["present"],a["frame"])==(reset[i]["t"],reset[i]["present"],reset[i]["frame"])
                audit[ds]["zero_hash_mismatch"] += a["label_hash"]["zero"]!=reset[i]["label_hash"]["reset_sensory"]
        audit[ds].update(videos=1,frames=len(fresh),objects=len(row["score_end"]))
        for window,slice_ in (("first",slice(0,1)),("suffix",slice(None))):
            item=dict(dataset=ds,video=vid,window=window)
            for method in METHODS:
                item[method]=per_video((fresh if method in METHODS[:3] else native)[slice_],method)
            maxdiff[ds,"copy",window]=max(maxdiff[ds,"copy",window],abs(item["copy"]-per_video(archived[slice_],"40")))
            if reset is not None:
                maxdiff[ds,"zero",window]=max(maxdiff[ds,"zero",window],abs(item["zero"]-per_video(reset[slice_],"reset_sensory")))
            metrics.append(item)
    assert {s:(v["videos"],v["frames"],v["objects"]) for s,v in audit.items()}=={
        "MOSEv2":(166,7835,335),"LVOSv2":(140,32887,238)}
    with (OUT/"per_video.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    result={}
    for ds in ("MOSEv2","LVOSv2"):
        result[ds]={}
        for window in ("first","suffix"):
            selected=[r for r in metrics if (r["dataset"],r["window"])==(ds,window)]
            avgs={m:fmean(r[m] for r in selected) for m in METHODS}
            contrasts={}
            for ref in ("copy","zero","small","base"):
                delta=np.array([r["learned"]-r[ref] for r in selected])
                contrasts[ref]=dict(**interval(delta), wins=int((delta>1e-7).sum()),
                                    ties=int((np.abs(delta)<=1e-7).sum()),losses=int((delta < -1e-7).sum()))
            result[ds][window]=dict(means=avgs,learned_minus=contrasts)
    out=dict(training=train,checkpoint_sha256=checkpoint,evaluation=version,
             audit=dict(audit),max_abs_control_jf_diff={":".join(k):v for k,v in maxdiff.items()},
             bootstrap_seed=20261201,bootstrap_videos=10000,results=result)
    (OUT/"summary.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    ds_names=list(result)
    windows=[(ds,w) for ds in ds_names for w in ("first","suffix")]
    body=["# Cutie sensory 1×1 변환기 검증", "",
          "논문 분할에서 학습한 단일 1×1 합성곱을 전환 시점에 한 번 적용했다. 기존 FIFO 주소·값 변환기는 epoch 40으로 고정했다. 학습형 변환의 추론 입력은 Small의 객체별 sensory이며, 평가 영상의 Base 과거 프레임과 Base sensory를 참조하지 않는다. [설정과 진행 기록](진행기록.md)","",
          "| 방법 | MOSEv2 첫 출력 | MOSEv2 전체 구간 | LVOSv2 첫 출력 | LVOSv2 전체 구간 |",
          "|---|---:|---:|---:|---:|"]
    for m in METHODS:
        body.append("| "+NAMES[m]+" | "+" | ".join(f"{result[ds][w]['means'][m]:.2f}" for ds,w in windows)+" |")
    body += ["","| 학습형과 대조군의 J&F 차이 [95% 구간] | MOSEv2 첫 출력 | MOSEv2 전체 구간 | LVOSv2 첫 출력 | LVOSv2 전체 구간 |","|---|---:|---:|---:|---:|"]
    for ref in ("copy","zero","small","base"):
        cs=[result[ds][w]["learned_minus"][ref] for ds,w in windows]
        body.append("| 학습형 − "+NAMES[ref]+" | "+" | ".join(f"{c['delta']:+.2f} [{c['low']:+.2f}, {c['high']:+.2f}]" for c in cs)+" |")
    parts=train["partitions"]
    body+=["","## 학습 및 검증","",
      f"MOSEv2 학습 {parts['MOSEv2']['videos']:,}편과 LVOSv2 학습 {parts['LVOSv2']['videos']:,}편에서 같은 객체·프레임·공간 위치의 Small/Base 쌍을 각각 {parts['MOSEv2']['sites']:,}개와 {parts['LVOSv2']['sites']:,}개 얻었다. 영상별 동일 가중치를 부여한 ridge 회귀로 편향을 포함한 65,792개 파라미터를 구했다. 표준화는 학습 통계만 사용하고 배포 체크포인트의 가중치와 편향에 반영했다. 검증 점수로 파라미터나 회귀 계수를 선택하지 않았다. [학습 집계](training.json) · [가중치](sensory.pt)","",
      "중간 전환에 등록된 객체만 같은 RGB·프롬프트·프레임에서 채점했다. 영상 내 각 객체의 프레임 평균을 구한 뒤 객체와 영상을 균등 평균했다. MOSEv2 166편·335객체·7,835프레임과 LVOSv2 140편·238객체·32,887프레임이 포함됐다. 첫 출력은 전환 직후 첫 프레임이다. 차이의 95% 구간은 데이터셋 안에서 영상을 짝지어 10,000회 복원추출해 계산했다. 검증 분할은 기존 실험과 같으며 독립 외부 시험에 해당하지 않는다.","",
      f"기존 직접 복사 결과와 프레임 라벨 해시가 다른 수는 MOSEv2 {audit['MOSEv2']['copy_hash_mismatch']}/7,835, LVOSv2 {audit['LVOSv2']['copy_hash_mismatch']}/32,887이다. 기존 MOSEv2 0 초기화와는 {audit['MOSEv2']['zero_hash_mismatch']}/7,835가 달랐다. 이번 세 전환 조건은 같은 실행에서 직접 측정했고, Small·Base 단독 점수는 기존의 동일 프레임 원자료를 사용했다.","",
      "[영상별 결과](per_video.csv) · [집계와 신뢰구간](summary.json) · [프레임별 원자료](raw/) · [실제 전환 코드](evaluate_sensory.py)"]
    (OUT/"결과.md").write_text("\n".join(body)+"\n")


if __name__=="__main__":
    main()
