"""Build a larger->smaller state-training index on the IEIE paper split.

Takes the verified smaller->larger split index for the same pair, reverses every
state pair, keeps only cases whose video is train/validation in ieie_split.json
and takes the role from that file. Test videos are dropped.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

from vos_memory_inspector.state_training.data import read_index
from vos_memory_inspector.state_training.split_index import IEIE_SPLIT_POLICY
from vos_memory_inspector.state_training.storage import digest, save_json, sha256

DATASET = {"MOSEv2": "MOSEv2", "LVOS v2": "LVOSv2"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forward-index", type=Path, required=True, help="smaller-to-larger index.json")
    ap.add_argument("--ieie-split", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--direction", required=True, help="e.g. large-to-base_plus (the new direction)")
    args = ap.parse_args()

    sys.path.insert(0, str(args.ieie_split))
    from ieie_split import SPLIT_PATH, load_split
    split = load_split()

    src_name, tgt_name = args.direction.split("-to-")
    original = read_index(args.forward_index)
    fwd_src, fwd_tgt = original["model_direction"]
    new_src, new_tgt = fwd_tgt, fwd_src
    assert new_src.replace("-", "_").split("sam2.1_")[1] == src_name, (new_src, src_name)
    assert new_tgt.replace("-", "_").split("sam2.1_")[1] == tgt_name, (new_tgt, tgt_name)

    entries, counts, dropped = [], collections.Counter(), collections.Counter()
    for e in original["entries"]:
        case = dict(e["case"])
        ds = DATASET[case["dataset"]]
        role = split.role(ds, case["video_id"])
        if role not in ("train", "validation"):
            dropped[(ds, role)] += 1
            continue
        refs = list(reversed(e["state_files"]))
        assert f"/states/{src_name}/" in refs[0]["path"] and f"/states/{tgt_name}/" in refs[1]["path"], refs
        case["training_role"] = role
        entries.append(dict(case=case, records=e["records"], valid_indices=e["valid_indices"],
                            runtime_switch_frame=e["runtime_switch_frame"], memory_policy=e["memory_policy"],
                            state_files=refs, alignment=e["alignment"], sha256=digest(refs)))
        counts[(ds, role)] += 1

    payload = dict(schema_version=original["schema_version"], state=original["state"],
                   model_direction=[new_src, new_tgt], entries=entries,
                   identity=dict(expected_case_ids=[x["case"]["case_id"] for x in entries],
                                 reference_index_sha256=original["identity"]["reference_index_sha256"],
                                 reversed_from_index_sha256=sha256(args.forward_index)),
                   catalog_sha256=original["catalog_sha256"],
                   split_policy=IEIE_SPLIT_POLICY, ieie_split_sha256=sha256(SPLIT_PATH))
    payload["content_sha256"] = digest(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, payload)
    print(json.dumps(dict(direction=args.direction, kept={f"{r}/{d}": n for (d, r), n in sorted(counts.items())},
                          dropped={f"{r}/{d}": n for (d, r), n in sorted(dropped.items(), key=str)},
                          cases=len(entries), records=sum(x["records"] for x in entries))))


if __name__ == "__main__":
    main()
