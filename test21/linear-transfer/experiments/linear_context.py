"""Linear input expansion: shared spatial mean and pointer, no nonlinear features.

Accumulate record-level [pointer, mean(spatial)] paired moments. Combine them with
the frozen pixel-level moments to obtain exact expanded spatial regression stats.
Every valid occurrence and all spatial locations retain their original weight.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

from linear_refinement import ROOT, read_frozen_run, score, choose
from linear_transfer.common import environment, save_torch, sha, write_json
from linear_transfer.data import load_pair
from linear_transfer.regression import Affine, Moments, metrics, solve

ALPHAS = [0., 1e-8, 1e-6, 1e-4, 1e-2, .1, 1.]


def record_features(source, target):
    valid = source.validity
    x = torch.cat((source.object_pointer[valid].double(),
                   source.spatial_memory[valid].mean((-1, -2), dtype=torch.float64)), 1)
    y = torch.cat((target.object_pointer[valid].double(),
                   target.spatial_memory[valid].mean((-1, -2), dtype=torch.float64)), 1)
    return x, y


def subset(stats, xindices, yindices):
    result = Moments(len(xindices), len(yindices))
    result.n = stats.n
    result.mx, result.my = stats.mx[xindices], stats.my[yindices]
    result.xx = stats.xx[xindices][:, xindices]
    result.xy = stats.xy[xindices][:, yindices]
    result.yy = stats.yy[yindices]
    return result


def expanded_spatial(local, joint, pointer_dim, extra):
    # Each record contributes the same number of spatial observations.
    if local.n % joint.n:
        raise ValueError("nonuniform record grid sizes")
    locations = local.n // joint.n
    dm = local.mx.numel()
    mean_ids = torch.arange(pointer_dim, pointer_dim + dm)
    extra_ids = {"pointer": torch.arange(pointer_dim), "mean": mean_ids,
                 "both": torch.arange(pointer_dim + dm)}[extra]
    result = Moments(dm + len(extra_ids), dm)
    result.n, result.my, result.yy = local.n, local.my, local.yy
    result.mx = torch.cat((local.mx, joint.mx[extra_ids]))
    result.xx[:dm, :dm] = local.xx
    cross = locations * joint.xx[mean_ids][:, extra_ids]
    result.xx[:dm, dm:], result.xx[dm:, :dm] = cross, cross.T
    result.xx[dm:, dm:] = locations * joint.xx[extra_ids][:, extra_ids]
    result.xy[:dm] = local.xy
    result.xy[dm:] = locations * joint.xy[extra_ids][:, mean_ids]
    return result


def accumulate(rows, cfg, output, identity):
    stats, done, elapsed = Moments(320, 320), 0, 0.
    if output.exists():
        previous = torch.load(output, map_location="cpu", weights_only=True)
        if previous["identity"] != identity:
            raise ValueError("changed resume inputs or code")
        stats = Moments.from_payload(previous["moments"])
        done, elapsed = previous["completed_pairs"], previous["seconds"]
        if previous["status"] == "complete":
            return stats, elapsed
    start = time.monotonic()
    xs, ys = [], []
    for index, row in enumerate(rows[done:], done + 1):
        source, target, _ = load_pair(row, cfg)
        x, y = record_features(source, target)
        xs.append(x)
        ys.append(y)
        if index % 25 == 0 or index == len(rows):
            stats.update(torch.cat(xs), torch.cat(ys))
            xs.clear()
            ys.clear()
            save_torch(output, dict(identity=identity, moments=stats.payload(),
                completed_pairs=index, total_pairs=len(rows),
                seconds=elapsed + time.monotonic() - start,
                status="complete" if index == len(rows) else "running"))
        if index % 500 == 0 or index == len(rows):
            print(output.stem, index, "/", len(rows), flush=True)
    if stats.n != sum(r["expected_records"] for r in rows):
        raise ValueError("record observation mismatch")
    return stats, elapsed + time.monotonic() - start


def run(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    report = dict(status="running", evidence="FP64 full-data sufficient-statistic MSE",
        inference="affine in all source state values; fixed average pooling is linear",
        selection="exploratory development; no independent test or VOS",
        alphas=ALPHAS, environment=environment(), input_sha256={}, results={}, costs={},
        code_sha256={str(Path(__file__).resolve()): sha(__file__),
                     str(Path(__file__).with_name("linear_refinement.py")): sha(Path(__file__).with_name("linear_refinement.py"))})
    exports = {}
    for dataset in ("lvos", "mose"):
        fixed, baselines, hashes = read_frozen_run(source, dataset)
        report["input_sha256"].update(hashes)
        fit_dir = source / f"{dataset}-fit"
        cfg = json.loads((fit_dir / "protocol.json").read_text())["config"]
        catalog = json.loads((fit_dir / "data_manifest.json").read_text())
        joint = {}
        for split in ("fit", "development"):
            rows = [r for r in catalog["rows"] if r["split"] == split]
            identity = dict(fingerprint=catalog["fingerprint"], split=split,
                            code_sha256=report["code_sha256"])
            path = destination / "stats" / f"{dataset}-{split}.pt"
            joint[split], seconds = accumulate(rows, cfg, path, identity)
            report["costs"][f"{dataset}-{split}"] = seconds
            j, f = joint[split], fixed[split]
            if j.n != f["pointer"].n or j.n * 4096 != f["spatial"].n:
                raise ValueError("original/expanded observation mismatch")
            for a, b in ((j.mx[:256], f["pointer"].mx), (j.mx[256:], f["spatial"].mx),
                         (j.my[:256], f["pointer"].my), (j.my[256:], f["spatial"].my),
                         (j.xx[:256, :256], f["pointer"].xx),
                         (j.xy[:256, :256], f["pointer"].xy)):
                torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-8)
        report["results"][dataset], exports[dataset] = {}, {}
        variants = {"pointer_plus_mean_spatial": {s: subset(joint[s], torch.arange(320), torch.arange(256))
                                                  for s in joint}}
        for extra in ("pointer", "mean", "both"):
            variants[f"spatial_plus_{extra}"] = {s: expanded_spatial(fixed[s]["spatial"], joint[s], 256, extra)
                                                   for s in joint}
        for name, stats in variants.items():
            head = name.split("_")[0]
            fit, dev = stats["fit"], stats["development"]
            candidates = [(score(fit, dev, model, name), model) for model in
                          (solve(fit, alpha) for alpha in ALPHAS)]
            row, best = choose(candidates)
            base = Affine(**baselines[head], diagnostics={})
            bm = metrics(fixed["development"][head], base, fixed["fit"][head].rms2())
            fm32 = Affine(best.weight.float().double(), best.bias.float().double(), {})
            result = dict(selected=row, candidates=[r for r, _ in candidates], baseline_mse=bm["mse"],
                          relative_mse_reduction_pct=100 * (1 - row["development_mse"] / bm["mse"]),
                          coefficients=best.weight.numel() + best.bias.numel(),
                          input_dim=len(fit.mx), output_dim=len(fit.my),
                          fp32_coefficients_fp64_arithmetic_mse=metrics(dev, fm32, fit.rms2())["mse"])
            report["results"][dataset][name] = result
            exports[dataset][name] = dict(weight=best.weight.float(), bias=best.bias.float(),
                                          input_order={"pointer_plus_mean_spatial": "pointer, mean_spatial",
                                                       "spatial_plus_pointer": "local_spatial, pointer",
                                                       "spatial_plus_mean": "local_spatial, mean_spatial",
                                                       "spatial_plus_both": "local_spatial, pointer, mean_spatial"}[name],
                                          selected_alpha=row["alpha"])
            print(dataset, name, row["development_mse"], result["relative_mse_reduction_pct"], "%", flush=True)
        write_json(destination / "results.json", report)
    save_torch(destination / "exploratory_context_fp32.pt", dict(schema="linear_transfer.context_affine.v1",
               optimizer_steps=0, orientation="row_vectors: y=x@W+b", independent_test_validated=False,
               datasets=exports))
    for path, digest in report["input_sha256"].items():
        if sha(path) != digest:
            raise ValueError("frozen input changed")
    report.update(status="complete", invocation_seconds=time.monotonic() - start)
    write_json(destination / "results.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.source.resolve(), args.output.resolve())
