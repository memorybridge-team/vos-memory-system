"""Check the completed run and summarize held-out memory and video metrics."""
import json
from pathlib import Path
from statistics import fmean

from build_manifest import digest

HERE = Path(__file__).resolve().parent
METHODS = {"small": "Small 단독", "base": "Base 단독", "direct": "직접 복사",
           "davis_v1": "DAVIS 학습 v1", "paper_split": "논문 분할 학습"}


def read(name):
    return json.loads((HERE / name).read_text())


def main():
    cfg = read("configuration.json")
    history = read("history.json")
    result = read("validation.json")
    assert len(history) == cfg["epochs"] and [r["epoch"] for r in history] == list(range(1,len(history)+1))
    selected = max(history, key=lambda row: row["q"])
    assert result["checkpoint_sha256"] == digest(HERE / "best.pt")
    assert result["epoch"] == selected["epoch"] and result["q"] == selected["q"]
    assert cfg["manifest_sha256"] == digest(HERE / "manifest.json")
    partitions = cfg["partitions"]
    lines = ["# 논문 분할로 재학습한 Cutie FIFO Translator", "",
             f"두 GPU에서 {len(history)} epoch, {sum(r['updates'] for r in history):,}회 업데이트를 완료했다. "
             f"검증 R² 평균 Q는 {selected['epoch']} epoch에서 {selected['q']:.4f}로 가장 높았다. "
             f"체크포인트 SHA-256은 `{result['checkpoint_sha256']}`이다.",
             "", "| 데이터셋 | 학습 영상 | 학습 쌍 | 검증 영상 | 검증 쌍 |", "|---|---:|---:|---:|---:|"]
    for ds in ("MOSEv2","LVOSv2"):
        a,b = (partitions[r][ds] for r in ("train","validation"))
        lines.append(f"| {ds} | {a['videos']:,} | {a['pairs']:,} | {b['videos']:,} | {b['pairs']:,} |")
    lines.extend(["", "## 메모리 재구성", "",
                  "| 데이터셋 | 방법 | key R² | log-shrinkage R² | value R² |",
                  "|---|---|---:|---:|---:|"])
    for ds in ("MOSEv2","LVOSv2"):
        for key,label in (("direct","직접 복사"),("davis_v1","DAVIS 학습 v1"),("translator","논문 분할 학습")):
            vals = [r["r2"] for r in result["validation"][ds][key].values()]
            lines.append(f"| {ds} | {label} | {vals[0]:.4f} | {vals[1]:.4f} | {vals[2]:.4f} |")
    lines.extend(["", "## 50% 전환 진단", "",
                  "| 방법 | MOSEv2 4편 J&F | LVOSv2 4편 J&F |", "|---|---:|---:|"])
    cut_plan = read("cut_plan.json")
    assert len(cut_plan) == 8
    plan_sig = digest(HERE / "cut_plan.json")
    results = {}
    for row in cut_plan:
        ds,v = row["dataset"],row["video"]
        for method in METHODS:
            item = read(f"validation_rollouts/{ds}-{v}-{method}.json")
            assert item["signature"] == dict(checkpoint=result["checkpoint_sha256"], plan=plan_sig, method=method, **row)
            frames = item["frames"]
            assert [f["t"] for f in frames] == list(range(row["cut"]+1,row["n"]))
            assert all(set(f["scores"]) == set(map(str,row["ids"])) for f in frames)
            results[ds,v,method] = 100*fmean(fmean(fmean(obj) for obj in f["scores"].values()) for f in frames)
    for key,label in METHODS.items():
        by_dataset = [fmean(x for (d,_,m),x in results.items() if d==ds and m==key) for ds in ("MOSEv2","LVOSv2")]
        lines.append(f"| {label} | {by_dataset[0]:.2f} | {by_dataset[1]:.2f} |")
    lines += [""]
    for ds in ("MOSEv2", "LVOSv2"):
        delta = [(v, x - results[d, v, "davis_v1"])
                 for (d, v, m), x in results.items() if d == ds and m == "paper_split"]
        max_video, max_diff = max(delta, key=lambda entry: abs(entry[1]))
        lines += [f"{ds}에서 새 모델과 DAVIS v1의 평균 차이는 {fmean(x for _, x in delta):+.2f}점이다. "
                  f"절대 차이가 가장 큰 영상은 `{max_video}`({max_diff:+.2f}점)이다.", ""]
    lines += ["검증 영상 안에서 전환 이후의 객체·프레임을 평균한 뒤 영상을 균등 집계했다. "
              "각 데이터셋의 4편에서 큰 변화가 일부 영상에 집중됐고, 메모리 재구성의 개선이 "
              "두 표본에서 일관된 분할 개선으로 이어지지는 않았다. 실제 전환 진단의 표본은 모델 선택용 "
              "검증 분할에서 고정했다. 전체 학습과 검증에서 Cutie MEGA 두 모델의 가중치를 고정했다.", "",
              "[설정](configuration.json) · [학습 이력](history.json) · [검증 원자료](validation.json) · "
              "[영상별 진단](validation_rollouts/) · [재현 절차](README.md)"]
    if (HERE / "cache_audit.json").exists():
        audit = read("cache_audit.json")
        assert audit["manifest_sha256"] == cfg["manifest_sha256"]
        assert all(partitions[r["role"]][r["dataset"]][r["metric"]] == r["count"] for r in audit["counts"])
        lines += ["", "3,689개 영상 캐시의 프레임·객체·격자 좌표와 전체 토큰 수를 대조했다. [캐시 검사](cache_audit.json)"]
    (HERE / "결과.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
