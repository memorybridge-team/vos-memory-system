"""Exploratory affine-only refinement using frozen full-data sufficient statistics.

Run with the existing SAM2 Python. No original experiment artifact is modified.
Development selects hyperparameters; these scores are not independent test scores.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from linear_transfer.common import environment, save_torch, sha, write_json
from linear_transfer.regression import Affine, Moments, metrics, per_feature_sse

ALPHAS = [0.] + [10. ** (i / 4) for i in range(-40, 5)]
RANKS = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 160, 176, 184, 188, 189, 192, 224, 256]


def affine(stats, weight, **details):
    return Affine(weight, stats.my - stats.mx @ weight, details)


def ridge_path(stats, standardized=False, alphas=ALPHAS):
    gram = (stats.xx + stats.xx.T) / (2 * stats.n)
    cross = stats.xy / stats.n
    scale = gram.diag().clamp_min(0).sqrt() if standardized else torch.ones_like(stats.mx)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    gz = gram / scale[:, None] / scale[None, :]
    cz = cross / scale[:, None]
    values, vectors = torch.linalg.eigh(gz)
    if values[-1] <= 0 or values[0] < -values[-1] * 1e-10:
        raise ValueError("invalid input covariance")
    cutoff = values[-1] * 1e-12
    for alpha in alphas:
        penalty = float(alpha * gz.trace() / len(gz))
        if alpha == 0:
            keep = values > cutoff
            v = vectors[:, keep]
            wz = v @ ((v.T @ cz) / values[keep, None])
        else:
            # Cholesky retains every dimension for positive penalties, as in v1.
            chol = torch.linalg.cholesky(gz + penalty * torch.eye(len(gz), dtype=gz.dtype))
            wz = torch.cholesky_solve(cz, chol)
        yield affine(stats, wz / scale[:, None], alpha=alpha,
                     lambda_value=penalty, standardized=standardized)


def pcr_path(stats):
    gram = (stats.xx + stats.xx.T) / (2 * stats.n)
    values, vectors = torch.linalg.eigh(gram)
    keep = values > values[-1] * 1e-12
    values, vectors = values[keep].flip(0), vectors[:, keep].flip(1)
    cross = stats.xy / stats.n
    for rank in sorted(set(r for r in RANKS if r <= len(values)) | {len(values)}):
        v = vectors[:, :rank]
        w = v @ ((v.T @ cross) / values[:rank, None])
        yield affine(stats, w, rank=rank, alpha=0.)


def reduced_rank_path(stats, base):
    # Eigenvectors of C.T (G + lambda I)^-1 C, equivalent to augmented-design SVD.
    kernel = (stats.xy / stats.n).T @ base.weight
    _, v = torch.linalg.eigh((kernel + kernel.T) / 2)
    v = v.flip(1)
    for rank in sorted(set(r for r in RANKS if r <= len(v)) | {len(v)}):
        vr = v[:, :rank]
        yield affine(stats, base.weight @ vr @ vr.T, **base.diagnostics, rank=rank)


def choose(rows):
    # Deterministic relative tie policy, favoring first candidate, then smaller alpha.
    best = min(r["development_mse"] for r, _ in rows)
    return next((r, m) for r, m in rows if r["development_mse"] <= best * (1 + 1e-8))


def outputwise_choice(fit, dev, path):
    errors = torch.stack([per_feature_sse(dev, m) for m in path])
    best = errors.min(0).values
    indices = (errors <= best[None, :] * (1 + 1e-8)).to(torch.int).argmax(0)
    w = torch.stack([path[int(i)].weight[:, j] for j, i in enumerate(indices)], dim=1)
    return affine(fit, w, alphas_by_output=[path[int(i)].diagnostics["alpha"] for i in indices])


def score(fit, dev, model, family):
    fm, dm = metrics(fit, model, fit.rms2()), metrics(dev, model, fit.rms2())
    return dict(family=family, **model.diagnostics, fit_mse=fm["mse"],
                development_mse=dm["mse"], development_r2=dm["r2_variance_weighted"])


def read_frozen_run(root, dataset):
    fit_dir = root / f"{dataset}-fit"
    audit = json.loads((fit_dir / "fit_report.json").read_text())
    hashes = {}
    stats = {}
    for split in ("fit", "development"):
        path = fit_dir / "stats" / f"{split}.pt"
        hashes[str(path)] = sha(path)
        if hashes[str(path)] != audit["stats_sha256"][split]:
            raise ValueError(f"changed statistics: {path}")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["status"] != "complete" or saved["completed_pairs"] != saved["total_pairs"]:
            raise ValueError("incomplete statistics")
        stats[split] = {h: Moments.from_payload(p) for h, p in saved["moments"].items()}
    path = fit_dir / "selection" / "solutions_fp64.pt"
    hashes[str(path)] = sha(path)
    baselines = torch.load(path, map_location="cpu", weights_only=True)["ridge"]
    return stats, baselines, hashes


def run(source, destination):
    if destination.exists():
        raise ValueError("use a new output directory; previous results are preserved")
    destination.mkdir(parents=True)
    start = time.monotonic()
    report = dict(status="running", evidence="FP64 analytical MSE from full sufficient statistics",
                  selection="exploratory, development reused; no independent test",
                  alphas=ALPHAS, ranks=RANKS, environment=environment(),
                  source_run=str(source), input_sha256={}, results={},
                  code_sha256={str(Path(__file__).resolve()): sha(__file__)})
    all_rows, exports = [], {}
    for dataset in ("lvos", "mose"):
        stats, baselines, hashes = read_frozen_run(source, dataset)
        report["input_sha256"].update(hashes)
        report["results"][dataset], exports[dataset] = {}, {}
        for head in ("spatial", "pointer"):
            fit, dev = stats["fit"][head], stats["development"][head]
            base = Affine(**baselines[head], diagnostics={})
            paths = {"fine_ridge": list(ridge_path(fit)),
                     "standardized_ridge": list(ridge_path(fit, standardized=True)),
                     "pcr": list(pcr_path(fit))}
            paths["reduced_rank_ridge"] = [m for b in paths["fine_ridge"]
                                           for m in reduced_rank_path(fit, b)]
            paths["outputwise_ridge"] = [outputwise_choice(fit, dev, paths["fine_ridge"])]
            winners = {}
            base_row = score(fit, dev, base, "original_selected_ridge")
            candidates = [(base_row, base)]
            for family, path in paths.items():
                rows = [(score(fit, dev, m, family), m) for m in path]
                row, model = choose(rows)
                winners[family] = dict(row, candidate_count=len(path),
                    relative_mse_reduction_pct=100 * (1 - row["development_mse"] / base_row["development_mse"]))
                candidates.append((row, model))
                all_rows.extend(dict(dataset=dataset, head=head, **r) for r, _ in rows)
            selected, best_model = choose(candidates)
            exported = Affine(best_model.weight.float().double(), best_model.bias.float().double(), {})
            selection = dict(selected,
                relative_mse_reduction_pct=100 * (1 - selected["development_mse"] / base_row["development_mse"]),
                fp32_coefficients_fp64_arithmetic_mse=metrics(dev, exported, fit.rms2())["mse"])
            report["results"][dataset][head] = dict(baseline=base_row, families=winners, selected=selection,
                counts={split: stats[split][head].n for split in stats})
            exports[dataset][head] = dict(weight=best_model.weight.float(), bias=best_model.bias.float(),
                                           selection=selection)
            print(dataset, head, json.dumps(selection), flush=True)
            write_json(destination / "results.json", report)
    # Distinct schema: do not label PCR or reduced-rank models as plain Ridge.
    export_path = destination / "exploratory_affine_fp32.pt"
    save_torch(export_path, dict(schema="linear_transfer.exploratory_affine.v1", optimizer_steps=0,
        orientation="row_vectors: y=x@W+b", independent_test_validated=False, datasets=exports))
    keys = sorted(set().union(*(r.keys() for r in all_rows)))
    with (destination / "candidates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(all_rows)
    for path, digest in report["input_sha256"].items():
        if sha(path) != digest:
            raise ValueError("input changed during search")
    report.update(status="complete", seconds=time.monotonic() - start,
                  export_sha256=sha(export_path), candidate_rows=len(all_rows))
    write_json(destination / "results.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.source.resolve(), args.output.resolve())
