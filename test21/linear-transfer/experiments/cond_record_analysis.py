#!/usr/bin/env python3
"""Does the state error of the translated conditioning record explain live J&F collapses?

The component diagnostic (run_vos_diag.sh) showed that, on the PUMaVOS videos where the S->L map
lost most J&F, the loss comes from the translated conditioning record's spatial memory: translated
pointers or translated recent records alone stay at the target's own score. Recent records and
pointers leave the bank within 6 and 16 frames after the switch; the conditioning record stays.

For every catalog case whose (video, object, switch frame) matches a live J&F case, this applies the
exported map to Small's records as large_vos_eval.py does (FP32 conv + spatial-mean term, BF16
hand-off, no gain) and compares with the target model's own records:
  * r2_within  1 - SSE / SST, SST around the record's own channel means (spatial pattern recovery)
  * contrast   norm of the translation's deviations from its channel means / the target's
  * object signal of the conditioning record: mean feature over prompt-mask cells minus mean over
    the other cells (mask area-resized to 64x64, as the frames are resized to 1024x1024);
    obj_ratio = |d_translated| / |d_target|, obj_cos = cosine(d_translated, d_target)
Then rank correlations (Spearman, video-clustered bootstrap CI) between those metrics and the
per-case J&F loss (method - target's own run), and the metrics of collapsed vs intact cases.

  python cond_record_analysis.py --catalog /workspace/states/indexes/catalog.json --root /workspace/states \
      --mappers vos/mappers_fp32.pt --jf large:pumavos:vos/runs/unseen/large_pumavos \
      --jf large:m3vos:vos/runs/unseen/large_m3vos --output vos/cond_record_analysis.json
"""
import argparse
import glob
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from large_closed_form import MODELS, video_id  # noqa: E402

import unseen_eval as live  # noqa: E402  (design review evaluator: GT loader)

PAIR = {"large": ("S2L", "L"), "base": ("S2B", "B")}
DATASET = {"pumavos": "PUMaVOS", "m3vos": "M3VOS"}
MAPS = {"conv": ("conv3_mean", "shared"), "affine": ("affine", "shared")}


def load_states(root, row):
    states = {}
    for key, model in MODELS.items():
        path = Path(root) / row[model]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != Path(str(path) + ".sha256").read_text().split()[0]:
            raise ValueError(f"sha256 mismatch: {path}")
        states[key] = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)["canonical_state"]
    return states


def translate(x, sp):
    """Exactly the spatial arithmetic of large_vos_eval.linear (FP32), then the BF16 hand-off."""
    w, b = sp["weight"].float(), sp["bias"].float()
    kernel = w[:576].reshape(3, 3, 64, 64).permute(3, 2, 0, 1).contiguous()
    mean = x.mean((2, 3))
    out = F.conv2d(x, kernel, b, padding=1) + (mean @ w[576:640])[:, :, None, None]
    return out.bfloat16().float()


def record_metrics(out, y):
    oc, yc = out - out.mean((2, 3), keepdim=True), y - y.mean((2, 3), keepdim=True)
    sse, sst = ((out - y) ** 2).sum((1, 2, 3)), (yc ** 2).sum((1, 2, 3))
    return dict(r2_within=(1 - sse / sst).tolist(), contrast=(oc.flatten(1).norm(dim=1) / yc.flatten(1).norm(dim=1)).tolist(),
                mse=(sse / out[0].numel()).tolist())


def object_signal(x, frac):
    wo, wb = frac / frac.sum(), (1 - frac) / (1 - frac).sum()
    return (x * wo).sum((1, 2)) - (x * wb).sum((1, 2))


def jf_cases(directory):
    out = {}
    for path in glob.glob(os.path.join(directory, "cases", "*.json")):
        r = json.loads(Path(path).read_text())
        for label, row in r["switches"].items():
            out[(r["video"], int(r["object"]), int(row["switch"]))] = dict(
                label=label, start=r["start"], scores={m: v["JF"] for m, v in row.items() if isinstance(v, dict) and v.get("JF") is not None})
    return out


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def clustered_spearman(a, b, videos, rng, draws=2000):
    unique = sorted(set(videos))
    groups = [np.flatnonzero(np.array(videos) == v) for v in unique]
    values = []
    for _ in range(draws):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if np.std(a[idx]) > 0 and np.std(b[idx]) > 0:
            values.append(spearman(a[idx], b[idx]))
    return [float(np.quantile(values, .025)), float(np.quantile(values, .975))]


def analyse(cases, method, metric_names, rng):
    rows = [c for c in cases if method in c["scores"]]
    loss = np.array([100 * (c["scores"][method] - c["scores"]["base"]) for c in rows])
    small = np.array([100 * (c["scores"]["small"] - c["scores"]["base"]) for c in rows])
    videos = [c["video"] for c in rows]
    collapsed = (loss < -20) & (small > -10)  # the map lost the object although Small still had it
    intact = np.abs(loss) <= 5
    out = dict(cases=len(rows), collapsed=int(collapsed.sum()), intact=int(intact.sum()), metrics={})
    for name in metric_names:
        v = np.array([c["metrics"][method][name] for c in rows])
        out["metrics"][name] = dict(spearman_with_loss=spearman(v, loss), ci95=clustered_spearman(v, loss, videos, rng),
                                    collapsed_mean=float(v[collapsed].mean()) if collapsed.any() else None,
                                    intact_mean=float(v[intact].mean()) if intact.any() else None, all_mean=float(v.mean()))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--mappers", required=True)
    parser.add_argument("--jf", action="append", required=True, help="target:dataset:case_directory")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    maps = torch.load(args.mappers, map_location="cpu", weights_only=True)["maps"]
    catalog = json.loads(Path(args.catalog).read_text())
    rng = np.random.default_rng(7)
    report = dict(mappers=args.mappers, mappers_sha256=hashlib.sha256(Path(args.mappers).read_bytes()).hexdigest(), runs={})
    for spec in args.jf:
        target, dataset, directory = spec.split(":", 2)
        pair, tkey = PAIR[target]
        jf = jf_cases(directory)
        rows = [r for r in catalog if r["dataset"] == DATASET[dataset]]
        videos, cases, unmatched_cond = {}, [], 0
        for row in rows:
            align = row.get("alignment") or row.get("large_alignment")
            key = (video_id(row), int(align["object_id"]), int(align["switch_frame_id"]))
            if key not in jf:
                continue
            item = jf[key]
            states = load_states(args.root, row)
            s, t = states["S"], states[tkey]
            valid = s.validity[0, 0]
            cond = s.is_conditioning[0, 0][valid]
            frames = s.frame_indices[0, 0][valid]
            xS, y = s.spatial_memory[0, 0][valid].float(), t.spatial_memory[0, 0][valid].float()
            if key[0] not in videos:
                videos[key[0]] = live.Video(dataset, key[0])
            label, void = videos[key[0]].labels(item["start"])
            mask = torch.from_numpy(((label == key[1]) & ~void).astype(np.float32))[None, None]
            frac = F.interpolate(mask, size=(64, 64), mode="area")[0, 0]
            c = int(cond.nonzero()[0, 0])
            if int(frames[c]) != int(item["start"]):
                unmatched_cond += 1
            metrics = {}
            for method, (candidate, group) in MAPS.items():
                out = translate(xS, maps[pair]["spatial"][candidate][group])
                m = record_metrics(out, y)
                dT, dL = object_signal(out[c], frac), object_signal(y[c], frac)
                rest = [i for i in range(len(cond)) if i != c]
                metrics[method] = dict(cond_r2_within=m["r2_within"][c], cond_contrast=m["contrast"][c], cond_mse=m["mse"][c],
                                       rest_r2_within=float(np.mean([m["r2_within"][i] for i in rest])) if rest else None,
                                       rest_contrast=float(np.mean([m["contrast"][i] for i in rest])) if rest else None,
                                       obj_ratio=float(dT.norm() / dL.norm()), obj_cos=float(F.cosine_similarity(dT, dL, dim=0)),
                                       obj_area=float(frac.mean()))
            cases.append(dict(video=key[0], object=key[1], switch=key[2], label=item["label"], scores=item["scores"],
                              records=int(valid.sum()), metrics=metrics))
        names = ["cond_r2_within", "cond_contrast", "obj_ratio", "obj_cos", "obj_area", "rest_r2_within", "rest_contrast"]
        summary = {method: analyse(cases, method, names, rng) for method in MAPS if any(method in c["scores"] for c in cases)}
        report["runs"][f"{target}:{dataset}"] = dict(directory=directory, pair=pair, jf_cases=len(jf), matched=len(cases),
                                                     cond_frame_mismatch=unmatched_cond, summary=summary, cases=cases)
        print(f"== {target}:{dataset} {pair}: matched {len(cases)} of {len(jf)} J&F cases; cond frame mismatches {unmatched_cond}")
        for method, block in summary.items():
            print(f"  {method}: {block['cases']} cases, collapsed {block['collapsed']}, intact {block['intact']}")
            for name, v in block["metrics"].items():
                fmt = lambda z: "-" if z is None else f"{z:.3f}"  # noqa: E731
                print(f"    {name:15s} rho {v['spearman_with_loss']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]"
                      f"  collapsed {fmt(v['collapsed_mean'])}  intact {fmt(v['intact_mean'])}  all {fmt(v['all_mean'])}")
    Path(args.output).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
