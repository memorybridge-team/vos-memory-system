"""Resumable statistics, development selection and immutable run artifacts."""
import csv
from pathlib import Path
import time

import torch

from .common import (ROOT, digest, read_json, write_json, save_torch, sha, source_hashes,
                     environment, peak_memory_bytes)
from .data import catalog, load_pair, chunks, HEADS, legacy_fingerprint
from .mapper import export
from .regression import Moments, Affine, solve, metrics, select_alpha


def frozen_context(cfg, collection):
    code = source_hashes([Path(cfg["translator_repo"]) / "src"])
    for name in ("state_pairs.py", "core.py", "manifest.py", "comparable_training.py", "training.py"):
        p = Path(cfg["test10_dir"]) / name
        code[str(p)] = sha(p)
    context = dict(config=cfg, collection_fingerprint=collection["fingerprint"],
        scope=collection["scope"], environment=environment(), code_hashes=code)
    context["identity"] = digest(context)
    return context


def verify_files(hashes):
    for name, expected in hashes.items():
        if sha(name) != expected:
            raise ValueError(f"frozen file changed: {name}")


def load_run(run, *, require_current_code=True):
    run = Path(run).resolve()
    context, collection = read_json(run / "protocol.json"), read_json(run / "data_manifest.json")
    audit = read_json(run / "fit_report.json")
    if audit.get("status") != "complete":
        raise ValueError("completed statistics run required")
    if sha(run / "protocol.json") != audit["protocol_sha256"] or sha(run / "data_manifest.json") != audit["manifest_sha256"]:
        raise ValueError("run protocol/manifest hash mismatch")
    if collection["fingerprint"] != context["collection_fingerprint"]:
        raise ValueError("run identity mismatch")
    if require_current_code:
        verify_files(context["code_hashes"])
        torch.set_num_threads(context["config"]["threads"])
        torch.use_deterministic_algorithms(True)
        if environment() != context["environment"]:
            raise ValueError("runtime differs from the frozen experiment environment")
    stats = {}
    for split in ("fit", "development"):
        path = run / "stats" / f"{split}.pt"
        if sha(path) != audit["stats_sha256"][split]:
            raise ValueError("statistics hash mismatch")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["identity"] != context["identity"] or payload["status"] != "complete":
            raise ValueError("statistics provenance mismatch")
        stats[split] = {h: Moments.from_payload(v) for h, v in payload["moments"].items()}
    return context, collection, stats


def accumulate(rows, cfg, identity, destination, resume=False):
    stats = {h: Moments(d, d) for h, d in HEADS.items()}
    count, records, io_seconds, calculation_seconds, elapsed = 0, 0, 0., 0., 0.
    if resume and destination.exists():
        saved = torch.load(destination, map_location="cpu", weights_only=True)
        if saved["identity"] != identity or not 0 <= saved["completed_pairs"] <= len(rows):
            raise ValueError("statistics checkpoint belongs to another run")
        count, records = saved["completed_pairs"], saved["records"]
        stats = {h: Moments.from_payload(s) for h, s in saved["moments"].items()}
        io_seconds, calculation_seconds, elapsed = (saved[k] for k in ("io_seconds", "calculation_seconds", "seconds"))
    started = time.perf_counter()
    def checkpoint(status):
        save_torch(destination, dict(identity=identity, status=status, completed_pairs=count,
            total_pairs=len(rows), records=records, moments={h: s.payload() for h, s in stats.items()},
            io_seconds=io_seconds, calculation_seconds=calculation_seconds,
            seconds=elapsed + time.perf_counter() - started))
        write_json(destination.with_suffix(".progress.json"), dict(status=status,
            completed_pairs=count, total_pairs=len(rows), records=records,
            seconds=elapsed + time.perf_counter() - started))
    for row in rows[count:]:
        tick = time.perf_counter()
        source, target, _ = load_pair(row, cfg)
        io_seconds += time.perf_counter() - tick
        tick = time.perf_counter()
        for head, x, y in chunks(source, target, cfg["chunk_rows"]):
            stats[head].update(x, y)
        calculation_seconds += time.perf_counter() - tick
        records += source.valid_record_count()
        count += 1
        if count % cfg["checkpoint_pairs"] == 0 or count == len(rows):
            checkpoint("accumulating")
            print(f"{row['split']}: {count}/{len(rows)} pairs, {records} records", flush=True)
    if records != sum(r["expected_records"] for r in rows) or stats["pointer"].n != records or stats["spatial"].n != records * 4096:
        raise ValueError("observation counts do not match the frozen manifest")
    checkpoint("complete")
    return stats, dict(pairs=count, records=records, spatial_rows=stats["spatial"].n,
        pointer_rows=stats["pointer"].n, io_seconds=io_seconds, calculation_seconds=calculation_seconds,
        seconds=elapsed + time.perf_counter() - started)


def fit(cfg, output, *, resume=False, smoke_videos=None, seed=7):
    output = Path(output).resolve()
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    collection = catalog(cfg, smoke_videos, seed)
    collection["legacy_fingerprint"] = legacy_fingerprint(collection)
    context = frozen_context(cfg, collection)
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise ValueError("output is not empty; use a new directory or --resume")
        old = read_json(output / "protocol.json")
        if old != context or read_json(output / "data_manifest.json") != collection:
            raise ValueError("resume requires unchanged code, environment, config and input files")
        if (output / "fit_report.json").exists() and read_json(output / "fit_report.json").get("status") == "complete":
            load_run(output)
            print(f"completed statistics already exist: {output}", flush=True)
            return output
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "protocol.json", context)
        write_json(output / "data_manifest.json", collection)
    report = dict(status="accumulating", scope=collection["scope"],
        protocol_sha256=sha(output / "protocol.json"), manifest_sha256=sha(output / "data_manifest.json"),
        counts=collection["counts"], stats_sha256={}, costs={}, semantics="state_reconstruction_only")
    write_json(output / "fit_report.json", report)
    try:
        for split in ("fit", "development"):
            selected = [r for r in collection["rows"] if r["split"] == split]
            path = output / "stats" / f"{split}.pt"
            moments, costs = accumulate(selected, cfg, context["identity"], path, resume)
            report["costs"][split] = costs
            report["stats_sha256"][split] = sha(path)
            if split == "fit":
                report["fit_rms"] = {h: s.rms2() ** .5 for h, s in moments.items()}
                if collection["reference_rms"]:
                    import math
                    for h in HEADS:
                        if not math.isclose(report["fit_rms"][h], collection["reference_rms"][h], rel_tol=1e-7, abs_tol=1e-12):
                            raise ValueError("fit RMS differs from original index")
            write_json(output / "fit_report.json", report)
        verify_files(context["code_hashes"])
        report["status"] = "complete"
    except BaseException as exc:
        report.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report.update(invocation_seconds=time.perf_counter() - started, peak_process_memory_bytes=peak_memory_bytes())
        write_json(output / "fit_report.json", report)
    return output


def select(run, output, alphas=None):
    """No pair files are opened: alpha sweeps use saved sufficient statistics."""
    started = time.perf_counter()
    run, output = Path(run).resolve(), Path(output).resolve()
    context, collection, stats = load_run(run)
    cfg = context["config"]
    alphas = cfg["alphas"] if alphas is None else alphas
    import math
    if 0 not in alphas or any(not math.isfinite(a) or a < 0 for a in alphas) or len(set(alphas)) != len(alphas):
        raise ValueError("unique finite nonnegative alphas including 0 required")
    if output.exists() and any(output.iterdir()):
        raise ValueError("selection output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    sweep, maps, selected, state_metrics = [], {"ols": {}, "ridge": {}}, {}, {}
    solve_seconds, selection_seconds = 0., 0.
    for head in HEADS:
        fit_stats, dev_stats = stats["fit"][head], stats["development"][head]
        rms2 = fit_stats.rms2()
        candidates, solutions = [], {}
        for alpha in sorted(alphas):
            tick = time.perf_counter()
            model = solve(fit_stats, alpha, cfg["rank_rtol"])
            solve_seconds += time.perf_counter() - tick
            tick = time.perf_counter()
            fm, dm = metrics(fit_stats, model, rms2), metrics(dev_stats, model, rms2)
            selection_seconds += time.perf_counter() - tick
            row = dict(head=head, alpha=alpha, lambda_value=model.diagnostics["lambda_value"],
                fit_mse=fm["mse"], development_mse=dm["mse"], development_normalized_mse=dm["normalized_mse"])
            candidates.append(row); sweep.append(row); solutions[alpha] = model
        chosen = select_alpha(candidates, cfg.get("relative_tie", 1e-8))
        selected[head] = dict(chosen, selection="OLS selected" if chosen["alpha"] == 0 else "Ridge selected")
        maps["ols"][head], maps["ridge"][head] = solutions[0], solutions[chosen["alpha"]]
        direct = Affine(torch.eye(HEADS[head], dtype=torch.float64), torch.zeros(HEADS[head], dtype=torch.float64), {})
        state_metrics[head] = {method: {split: metrics(stats[split][head], model, rms2,
            cfg.get("r2_variance_floor", 1e-12)) for split in stats}
            for method, model in (("direct", direct), ("ols", maps["ols"][head]), ("ridge", maps["ridge"][head]))}
    with (output / "alpha_sweep.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(sweep[0]))
        writer.writeheader(); writer.writerows(sweep)
    export_start = time.perf_counter()
    for method, heads in maps.items():
        export(output / "mapper" / f"{method}.pt", heads, method=f"closed_form_{method}",
            fingerprint=collection["fingerprint"], metadata=dict(scope=collection["scope"],
            stats_run=str(run), fit_rms={h: stats["fit"][h].rms2() ** .5 for h in HEADS},
            heads={h: m.diagnostics for h, m in heads.items()}, penalty="mean_squared_frobenius_plus_lambda_weight_norm"))
    save_torch(output / "solutions_fp64.pt", {method: {h: dict(weight=m.weight, bias=m.bias)
        for h, m in heads.items()} for method, heads in maps.items()})
    write_json(output / "state_metrics_fp64.json", state_metrics)
    report = dict(status="complete", stats_run=str(run), stats_report_sha256=sha(run / "fit_report.json"),
        scope=collection["scope"], collection_fingerprint=collection["fingerprint"], alphas=alphas,
        selected=selected, code_hashes=source_hashes(),
        costs=dict(solve_seconds=solve_seconds, development_selection_seconds=selection_seconds,
                   export_seconds=time.perf_counter() - export_start, total_seconds=time.perf_counter() - started),
        files={str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*")) if p.is_file()})
    write_json(output / "selection.json", report)
    (output / "report.md").write_text("# Closed-form 상태 회귀\n\n" +
        f"- Dataset: {cfg['dataset']}\n- Scope: {collection['scope']}\n" +
        "- 계수 선택: development 성분별 MSE\n- 실제 VOS 평가: 포함하지 않음\n\n" +
        "| 성분 | 선택 alpha | 선택 lambda | Development MSE |\n|---|---:|---:|---:|\n" +
        "".join(f"| {h} | {v['alpha']:.8g} | {v['lambda_value']:.8g} | {v['development_mse']:.8g} |\n" for h, v in selected.items()))
    print(f"selection: {selected}\nartifacts: {output}", flush=True)
    return output


def load_selection(path):
    path = Path(path).resolve()
    report = read_json(path / "selection.json")
    if report["status"] != "complete":
        raise ValueError("completed selection required")
    for name, checksum in report["files"].items():
        if sha(path / name) != checksum:
            raise ValueError(f"selection artifact changed: {name}")
    if sha(Path(report["stats_run"]) / "fit_report.json") != report["stats_report_sha256"]:
        raise ValueError("statistics report changed")
    context, collection, stats = load_run(report["stats_run"])
    if collection["fingerprint"] != report["collection_fingerprint"]:
        raise ValueError("selection data mismatch")
    return report, context, collection, stats
