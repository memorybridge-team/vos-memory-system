#!/usr/bin/env python3
"""Closed-form contrast gain for a fitted spatial map, from fit-split data only (no J&F tuning).

Least-squares predictions are shrunk: their spread around each record's spatial mean is smaller
than the target's. For a selected map, the per-channel gain is
    g_c = sqrt( sum_records sum_pos (y - mean_pos y)^2 / sum_records sum_pos (yhat - mean_pos yhat)^2 )
on fit cases, and the evaluator applies  yhat' = m + g * (yhat - m),  m = per-record channel mean of
yhat. m is linear in the source state, so yhat' stays an affine function of it. Also reports the
pooled scalar gain and the state MSE/R^2 cost of the gain on development and the external splits.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from large_closed_form import Cases, catalog_splits, video_id  # noqa: E402


def predict(maps, pair, spatial, group, x):
    sp = maps[pair]["spatial"][spatial][group]
    w = sp["weight"].to(x)
    kernel = w[:576].reshape(3, 3, 64, 64).permute(3, 2, 0, 1).contiguous()
    return F.conv2d(x, kernel, sp["bias"].to(x), padding=1) + (x.mean((2, 3)) @ w[576:640])[:, :, None, None]


def sample(rows, n):
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: hashlib.sha256(r["relative"].encode()).hexdigest()):
        key = (r["dataset"], video_id(r))
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
        if len(out) >= n:
            break
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mappers", required=True)
    parser.add_argument("--catalog", default="/workspace/states/indexes/catalog.json")
    parser.add_argument("--root", default="/workspace/states")
    parser.add_argument("--fit-cases", type=int, default=1000)
    parser.add_argument("--eval-cases", type=int, default=300)
    parser.add_argument("--maps", default="S2B:conv3_mean,S2L:conv3_mean,S2B:affine,S2L:affine")
    parser.add_argument("--output", required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    maps = torch.load(args.mappers, map_location="cpu", weights_only=True)["maps"]
    splits = catalog_splits(args.catalog)
    specs = [tuple(s.split(":")) for s in args.maps.split(",")]
    target = {"S2B": "xB", "S2L": "xL"}

    def run(rows, gains=None):
        acc = {s: dict(y=torch.zeros(64, dtype=torch.float64), p=torch.zeros(64, dtype=torch.float64),
                       sse=0., sse_gain=0., sst=0., n=0) for s in specs}
        loader = torch.utils.data.DataLoader(Cases(rows, args.root), batch_size=None, num_workers=4, prefetch_factor=2)
        for item in loader:
            x = item["xS"].float()
            for spec in specs:
                pair, spatial = spec
                y = item[target[pair]].double()
                yhat = predict(maps, pair, spatial, "shared", x).double()
                a = acc[spec]
                a["y"] += (y - y.mean((2, 3), keepdim=True)).square().sum((0, 2, 3))
                a["p"] += (yhat - yhat.mean((2, 3), keepdim=True)).square().sum((0, 2, 3))
                a["sse"] += float((yhat - y).square().sum())
                if gains is not None:
                    g = gains[spec][None, :, None, None]
                    m = yhat.mean((2, 3), keepdim=True)
                    a["sse_gain"] += float((m + g * (yhat - m) - y).square().sum())
                a["n"] += y.shape[0] * 4096
        return acc

    fit_rows = sample(splits["fit"], args.fit_cases)
    acc = run(fit_rows)
    gains, report = {}, dict(fit_cases=len(fit_rows), maps={})
    for spec, a in acc.items():
        g = (a["y"] / a["p"]).sqrt()
        gains[spec] = g
        report["maps"][":".join(spec)] = dict(gain_per_channel=g.tolist(), gain_scalar=float((a["y"].sum() / a["p"].sum()).sqrt()),
                                             gain_min=float(g.min()), gain_median=float(g.median()), gain_max=float(g.max()),
                                             within_record_variance_ratio=float(a["p"].sum() / a["y"].sum()))
    for split in ("development", "m3vos", "pumavos"):
        rows = sample(splits[split], args.eval_cases)
        acc = run(rows, gains)
        for spec, a in acc.items():
            report["maps"][":".join(spec)][split] = dict(cases=len(rows), mse=a["sse"] / (a["n"] * 64),
                                                         mse_gain=a["sse_gain"] / (a["n"] * 64),
                                                         within_record_variance_ratio=float(a["p"].sum() / a["y"].sum()))
    torch.save({":".join(k): v.float() for k, v in gains.items()}, Path(args.output).with_suffix(".pt"))
    Path(args.output).write_text(json.dumps(report, indent=1))
    for spec, r in report["maps"].items():
        print(spec, "scalar gain %.4f median %.4f [%.4f, %.4f]" % (r["gain_scalar"], r["gain_median"], r["gain_min"], r["gain_max"]),
              {s: (round(r[s]["mse"], 5), round(r[s]["mse_gain"], 5), round(r[s]["within_record_variance_ratio"], 3))
               for s in ("development", "m3vos", "pumavos")})


if __name__ == "__main__":
    main()
