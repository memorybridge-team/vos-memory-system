"""Build ieie_split.json, the single dataset split for every experiment.

Sources (both already verified against the paper run on the server):
  - test16/P4/translator-fifo-paper-split/manifest.json
      train/validation videos with the paper index's prompt and switch frames
  - test16/P4/translator-fifo-paper-split/heldout-fifo/plan.json
      held-out test videos (MOSEv2 internal test, PUMaVOS, VOST val)

Run from anywhere: python3 build_split.py
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
P4 = HERE.parent / "test16/P4/translator-fifo-paper-split"
MANIFEST = P4 / "manifest.json"
HELDOUT = P4 / "heldout-fifo/plan.json"
PINNED_MOSE_SPLIT = "9899ed2b3486c393b8f5981a13f57134c383b96da299973f022dddc310035f09"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads(MANIFEST.read_text())
    heldout = json.loads(HELDOUT.read_text())
    assert manifest["source_split_sha256"] == PINNED_MOSE_SPLIT
    assert heldout["split_sha256"] == PINNED_MOSE_SPLIT

    roles = {"train": {}, "validation": {}, "test": {}}
    cases = {"train": {}, "validation": {}, "test": {}}
    for v in manifest["videos"]:
        ds, role = v["dataset"], v["role"]
        roles[role].setdefault(ds, []).append(v["video"])
        cases[role].setdefault(ds, {})[v["video"]] = {
            "prompts": v["prompts"], "stops": v["stops"], "n_frames": v["n"]}
    for c in heldout["cases"]:
        ds = c["dataset"]
        if c["video"] not in cases["test"].get(ds, {}):
            roles["test"].setdefault(ds, []).append(c["video"])
        cases["test"].setdefault(ds, {})[c["video"]] = {
            "starts": c["starts"], "cuts": c["cuts"], "n_frames": c["n"]}
    for role in roles.values():
        for ds in role:
            role[ds] = sorted(role[ds])

    membership = manifest["original_mose_membership"]
    used = {vid for role in roles.values() for vid in role.get("MOSEv2", [])}
    unused = sorted(vid for vid in membership if vid not in used)

    # Guards: counts from the paper and no video in two roles.
    expected = {("train", "MOSEv2"): 2963, ("train", "LVOSv2"): 420,
                ("validation", "MOSEv2"): 166, ("validation", "LVOSv2"): 140,
                ("test", "MOSEv2"): 183, ("test", "PUMaVOS"): 24, ("test", "VOST"): 70}
    got = {(r, ds): len(v) for r, d in roles.items() for ds, v in d.items()}
    assert got == expected, got
    seen = {}
    for r, d in roles.items():
        for ds, vids in d.items():
            for vid in vids:
                assert (ds, vid) not in seen, (ds, vid, seen.get((ds, vid)), r)
                seen[ds, vid] = r
    assert set(roles["test"]["MOSEv2"]) == {
        k for k, v in membership.items() if v == "internal-test"}
    for r in ("train", "validation"):
        assert all(membership[vid] == r for vid in roles[r]["MOSEv2"])

    out = {
        "name": "ieie2026-paper-split",
        "description": "대한전자공학회 제출 논문 3.1절 분할. 모든 학습·검증·시험은 이 파일을 따른다.",
        "sources": {
            "mose_split_manifest_sha256": PINNED_MOSE_SPLIT,
            "mose_split_manifest_server_path": "/workspace/j700qtcgrg/CMMT-training-contracts/splits/mosev2_90_05_05_v1/split_manifest.json",
            "paper_index_sha256": manifest["source_index_sha256"],
            "local_manifest_sha256": sha256(MANIFEST),
            "local_heldout_plan_sha256": sha256(HELDOUT),
        },
        "data_roots": {
            "MOSEv2": {"train": "/workspace/j700qtcgrg/CMMT/data/MOSEv2/extracted/train",
                       "validation": "/workspace/j700qtcgrg/CMMT/data/MOSEv2/extracted/train",
                       "test": "/workspace/j700qtcgrg/CMMT/data/MOSEv2/extracted/train"},
            "LVOSv2": {"train": "/workspace/j700qtcgrg/CMMT/data/LVOSv2/extracted/train",
                       "validation": "/workspace/j700qtcgrg/CMMT/data/LVOSv2/extracted/valid"},
            "PUMaVOS": {"test": "/workspace/j700qtcgrg/CMMT/data/PUMaVOS/extracted/PUBLIC_PUMaVOS"},
            "VOST": {"test": "/workspace/j700qtcgrg/datasets/VOST/extracted/VOST"},
        },
        "counts": {f"{r}/{ds}": n for (r, ds), n in sorted(got.items())},
        "roles": roles,
        "mose_unused": {
            "note": "seed 7 분할에 속하지만 논문 인덱스에 사례가 없어 쓰지 않는 MOSEv2 영상. 어떤 역할로도 쓰지 않는다.",
            "videos": unused},
        "cases": cases,
    }
    path = HERE / "ieie_split.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=False) + "\n")
    print(path, sha256(path))
    for k, n in out["counts"].items():
        print(f"  {k}: {n}")
    print(f"  MOSEv2 unused: {len(unused)}")


if __name__ == "__main__":
    main()
