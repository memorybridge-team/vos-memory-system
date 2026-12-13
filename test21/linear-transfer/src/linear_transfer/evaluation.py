"""Observed output errors, including actual FP32 matmul and BF16 handoff."""
import csv
from pathlib import Path
import time

import torch

from .common import read_json, write_json, save_torch, digest, sha, peak_memory_bytes
from .data import load_pair, chunks, HEADS
from .mapper import load as load_mapper
from .pipeline import load_selection
from .regression import Affine


class ErrorAccumulator:
    def __init__(self, dimension):
        self.n = 0
        self.sse = torch.zeros(dimension, dtype=torch.float64)
        self.cos_sum, self.cos_count, self.zero_vectors = 0., 0, 0
        self.precision_sse = 0.

    def update(self, predicted, target, reference64):
        p, y = predicted.double(), target.double()
        if not torch.isfinite(p).all():
            raise ValueError("nonfinite mapper prediction")
        self.n += len(y)
        self.sse += (p - y).square().sum(0)
        self.precision_sse += float((p - reference64).square().sum())
        pn, yn = torch.linalg.vector_norm(p, dim=1), torch.linalg.vector_norm(y, dim=1)
        keep = (pn > 0) & (yn > 0)
        self.cos_sum += float(((p[keep] * y[keep]).sum(1) / (pn[keep] * yn[keep])).clamp(-1, 1).sum())
        self.cos_count += int(keep.sum())
        self.zero_vectors += int((~keep).sum())

    def result(self, stats, fit_rms2, variance_floor):
        if self.n != stats.n:
            raise ValueError("evaluation did not cover all frozen observations")
        keep = stats.yy / self.n > variance_floor
        mse = float(self.sse.sum() / (self.n * len(stats.my)))
        return dict(mse=mse, normalized_mse=mse / max(fit_rms2, 1e-12),
            cosine=self.cos_sum / self.cos_count if self.cos_count else None,
            cosine_zero_vector_rows_excluded=self.zero_vectors,
            r2_variance_weighted=1 - float(self.sse[keep].sum() / stats.yy[keep].sum()) if keep.any() else None,
            r2_excluded_coordinates=int((~keep).sum()), r2_variance_floor=variance_floor,
            observations=self.n, precision_mse_vs_fp64=self.precision_sse / (self.n * len(stats.my)))


def evaluate(selection_dir, *, split="both", adamw_dir=None, output=None, resume=False):
    started = time.perf_counter()
    selection_dir = Path(selection_dir).resolve()
    report, context, collection, stats = load_selection(selection_dir)
    cfg = context["config"]
    torch.set_num_threads(cfg["threads"])
    output = Path(output).resolve() if output else selection_dir / ("evaluation_with_adamw" if adamw_dir else "evaluation")
    occupied = output.exists() and any(output.iterdir())
    if occupied and not resume:
        raise ValueError("evaluation output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    maps64, maps32 = {}, {}
    solutions = torch.load(selection_dir / "solutions_fp64.pt", map_location="cpu", weights_only=True)
    for method in ("ols", "ridge"):
        maps64[method] = {h: Affine(v["weight"], v["bias"], {}) for h, v in solutions[method].items()}
        model, _ = load_mapper(selection_dir / "mapper" / f"{method}.pt", collection["fingerprint"])
        maps32[method] = model.maps()
    maps64["direct"] = {h: Affine(torch.eye(d, dtype=torch.float64), torch.zeros(d, dtype=torch.float64), {}) for h, d in HEADS.items()}
    maps32["direct"] = maps64["direct"]
    aw_evidence = None
    if adamw_dir:
        from .adamw import load_comparable
        model, aw_evidence = load_comparable(adamw_dir, context, collection)
        maps32["adamw"] = model.maps()
        maps64["adamw"] = {h: Affine(m.weight.double(), m.bias.double(), {}) for h, m in model.maps().items()}
    summary = dict(status="evaluating", scope=collection["scope"], dataset=cfg["dataset"],
        collection_fingerprint=collection["fingerprint"], selection_sha256=sha(selection_dir / "selection.json"),
        adamw=aw_evidence, metrics={}, fit_method_comparison="state_reconstruction_only")
    identity = digest(dict(selection=summary["selection_sha256"], adamw=aw_evidence,
                           split=split, protocol=context["identity"]))
    summary["resume_identity"] = identity
    summary["requested_split"] = split
    saved, prior_seconds = None, 0.
    restart = output / "resume.pt"
    if occupied:
        old = read_json(output / "metrics.json")
        if old.get("resume_identity") != identity:
            raise ValueError("evaluation resume requires unchanged selection, methods and split")
        if old["status"] == "complete":
            if sha(output / "metrics.csv") != old["metrics_csv_sha256"]:
                raise ValueError("completed evaluation CSV changed")
            return old
        prior_seconds = old.get("seconds", 0.)
        if restart.exists():
            saved = torch.load(restart, map_location="cpu", weights_only=True)
            if saved["identity"] != identity:
                raise ValueError("evaluation checkpoint identity mismatch")
            summary = saved["summary"]
            prior_seconds = max(prior_seconds, saved["seconds"])
    summary.update(status="evaluating")
    summary.pop("error", None)
    write_json(output / "metrics.json", summary)
    def checkpoint(split_name, completed_pairs, total_pairs, acc):
        save_torch(restart, dict(identity=identity, summary=summary, split=split_name,
            completed_pairs=completed_pairs, accumulators={k: vars(v) for k, v in acc.items()},
            seconds=prior_seconds + time.perf_counter() - started))
        write_json(output / "progress.json", dict(status="evaluating", split=split_name,
            completed_pairs=completed_pairs, total_pairs=total_pairs,
            seconds=prior_seconds + time.perf_counter() - started))
    try:
        for split_name in (("fit", "development") if split == "both" else (split,)):
            if split_name in summary["metrics"]:
                continue
            acc = {(m, h, precision): ErrorAccumulator(d) for m in maps64 for h, d in HEADS.items()
                   for precision in ("fp64", "fp32", "handoff")}
            rows = [r for r in collection["rows"] if r["split"] == split_name]
            start_pair = 0
            if saved and saved["split"] == split_name:
                start_pair = saved["completed_pairs"]
                if not 0 <= start_pair <= len(rows) or set(saved["accumulators"]) != set(acc):
                    raise ValueError("invalid evaluation checkpoint counters")
                for key, value in saved["accumulators"].items():
                    acc[key].__dict__.update(value)
            for i, row in enumerate(rows[start_pair:], start=start_pair):
                source, target, _ = load_pair(row, cfg)
                for head, x, y in chunks(source, target, cfg["chunk_rows"]):
                    for method in maps64:
                        ref = maps64[method][head](x.double())
                        fp32 = maps32[method][head](x.float())
                        handoff = fp32.to(torch.bfloat16).float() if head == "spatial" else fp32
                        for precision, predicted in (("fp64", ref), ("fp32", fp32), ("handoff", handoff)):
                            acc[method, head, precision].update(predicted, y, ref)
                if (i + 1) % cfg["checkpoint_pairs"] == 0 or i + 1 == len(rows):
                    checkpoint(split_name, i + 1, len(rows), acc)
                    print(f"evaluate {split_name}: {i + 1}/{len(rows)} pairs", flush=True)
            summary["metrics"][split_name] = {}
            for (method, head, precision), meter in acc.items():
                result = meter.result(stats[split_name][head], stats["fit"][head].rms2(), cfg.get("r2_variance_floor", 1e-12))
                summary["metrics"][split_name].setdefault(method, {}).setdefault(head, {})[precision] = result
            if split_name == "fit" and "adamw" in maps64:
                for head in HEADS:
                    ols = summary["metrics"]["fit"]["ols"][head]["fp64"]["mse"]
                    aw = summary["metrics"]["fit"]["adamw"][head]["fp64"]["mse"]
                    if ols > aw + max(1e-10, abs(aw) * 1e-8):
                        raise ValueError(f"OLS training MSE is worse than AW: {head}; check cutoff/observations")
            checkpoint(split_name, len(rows), len(rows), acc)
        flat_rows = [dict(split=s, method=m, head=h, precision=p, **value)
            for s, methods in summary["metrics"].items() for m, heads in methods.items()
            for h, precisions in heads.items() for p, value in precisions.items()]
        with (output / "metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat_rows[0]))
            writer.writeheader(); writer.writerows(flat_rows)
        summary["status"] = "complete"
        summary["metrics_csv_sha256"] = sha(output / "metrics.csv")
    except BaseException as exc:
        summary.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        summary.update(seconds=prior_seconds + time.perf_counter() - started, peak_process_memory_bytes=peak_memory_bytes())
        write_json(output / "metrics.json", summary)
        write_json(output / "progress.json", dict(status=summary["status"],
            completed_splits=list(summary["metrics"]), seconds=summary["seconds"]))
    print(f"evaluation: {output}", flush=True)
    return summary
