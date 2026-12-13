"""Reuse the existing test10 AdamW objective and scheduler on the same catalog."""
import importlib
import math
from pathlib import Path
import time

import torch

from .common import read_json, write_json, save_torch, digest, sha, peak_memory_bytes
from .data import external, load_pair
from .mapper import StateMapper, export, load as load_mapper
from .pipeline import load_run, verify_files


def recipe_module(cfg):
    external(cfg)
    return importlib.import_module("comparable_training")


class RecordData:
    def __init__(self, collection, cfg):
        self.collection, self.cfg = collection, cfg

    def batches(self, split, size, epoch=None, seed=7, skip_records=0):
        split = {"train": "fit", "validation": "development"}[split]
        rows = [r for r in self.collection["rows"] if r["split"] == split]
        if epoch is not None:
            order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
            rows = [rows[i] for i in order]
        pending = []
        for row in rows:
            if skip_records >= row["expected_records"]:
                skip_records -= row["expected_records"]
                continue
            source, target, _ = load_pair(row, self.cfg)
            indices = source.validity.nonzero().tolist()[skip_records:]
            skip_records = 0
            for b, o, k in indices:
                pending.append((source.spatial_memory[b, o, k], source.object_pointer[b, o, k],
                                target.spatial_memory[b, o, k], target.object_pointer[b, o, k]))
                if len(pending) == size:
                    yield tuple(torch.stack(v) for v in zip(*pending))
                    pending = []
        if pending:
            yield tuple(torch.stack(v) for v in zip(*pending))


def train(run, output, *, epochs=None, resume=False):
    started = time.perf_counter()
    context, collection, stats = load_run(run)
    cfg = context["config"]
    cmp = recipe_module(cfg)
    recipe = cmp.recipe()
    if epochs is not None:
        if collection["scope"] != "smoke" or epochs < 1:
            raise ValueError("epoch override is only allowed for a smoke run")
        recipe["epochs"] = epochs
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(recipe["seed"])
    torch.use_deterministic_algorithms(True)
    output = Path(output).resolve()
    occupied = output.exists() and any(output.iterdir())
    if occupied and not resume:
        raise ValueError("AdamW output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    data = RecordData(collection, cfg)
    model = StateMapper()
    records = collection["counts"]["fit"]["records"]
    updates = math.ceil(records / recipe["global_records"]) * recipe["epochs"]
    optimizer, scheduler = cmp.optimizer_and_scheduler(model, recipe, updates)
    scales = {h: s.rms2() ** .5 for h, s in stats["fit"].items()}
    report = dict(schema="linear_transfer.adamw.v1", status="training", config=recipe,
        collection_fingerprint=collection["fingerprint"], scope=collection["scope"],
        normalization=dict(scope="fit_only", scales=scales), stats_run=str(Path(run).resolve()),
        protocol_sha256=sha(Path(run) / "protocol.json"), history=[], optimizer_steps=0,
        completed_epochs=0, formal_recipe=recipe == cmp.recipe(), checkpoint=None)
    identity = digest(dict(protocol=report["protocol_sha256"], recipe=recipe,
                           data=collection["fingerprint"]))
    report["resume_identity"] = identity
    best_loss, start_epoch, seen, total, prior_seconds = float("inf"), 0, 0, 0., 0.
    restart = output / "resume.pt"
    if occupied:
        old = read_json(output / "train_report.json")
        if old.get("resume_identity") != identity:
            raise ValueError("AdamW resume requires unchanged protocol and recipe")
        if old["status"] == "complete":
            load_comparable(output, context, collection)
            return old
        if restart.exists():
            saved = torch.load(restart, map_location="cpu", weights_only=True)
            if saved["identity"] != identity:
                raise ValueError("AdamW resume checkpoint identity mismatch")
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            torch.set_rng_state(saved["rng"])
            report, start_epoch = saved["report"], saved["epoch_index"]
            seen, total, best_loss = saved["seen"], saved["total"], saved["best_loss"]
            prior_seconds = max(saved["seconds"], old.get("seconds", 0.))
        elif old.get("optimizer_steps", 0):
            raise ValueError("missing AdamW resume checkpoint")
    report.update(status="training")
    report.pop("error", None)
    write_json(output / "train_report.json", report)
    def checkpoint(epoch_index, seen_records, loss_total):
        save_torch(restart, dict(identity=identity, epoch_index=epoch_index,
            seen=seen_records, total=loss_total, best_loss=best_loss, report=report,
            model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            rng=torch.get_rng_state(), seconds=prior_seconds + time.perf_counter() - started))
        write_json(output / "progress.json", dict(status="training", epoch_index=epoch_index,
            epochs=recipe["epochs"], completed_epochs=report["completed_epochs"],
            epoch_records=seen_records, total_epoch_records=records,
            optimizer_steps=report["optimizer_steps"], total_optimizer_steps=updates,
            seconds=prior_seconds + time.perf_counter() - started))
        write_json(output / "train_report.json", report)
    if not restart.exists():
        checkpoint(0, 0, 0.)
    try:
        for epoch in range(start_epoch, recipe["epochs"]):
            model.train()
            for batch in data.batches("train", recipe["global_records"], epoch, recipe["seed"], skip_records=seen):
                loss = cmp.optimize_window(model, batch, optimizer, scales, recipe, "cpu")
                scheduler.step()
                report["optimizer_steps"] += 1
                seen += len(batch[0]); total += loss[0] * len(batch[0])
                if report["optimizer_steps"] % cfg["checkpoint_pairs"] == 0:
                    checkpoint(epoch, seen, total)
                    print(f"AdamW epoch {epoch+1}: {seen}/{records} records, step {report['optimizer_steps']}/{updates}", flush=True)
            if seen != records:
                raise ValueError("incomplete epoch coverage")
            dev = cmp.validate(model, data, scales, recipe, "cpu")
            if dev["records"] != collection["counts"]["development"]["records"]:
                raise ValueError("incomplete development coverage")
            item = dict(epoch=epoch + 1, train_loss=total / seen, validation=dev,
                optimizer_steps=report["optimizer_steps"], records=seen)
            report["history"].append(item)
            report["completed_epochs"] = epoch + 1
            meta = dict(scope=collection["scope"], epoch=epoch + 1, config=recipe,
                        validation=dev, normalization=report["normalization"])
            epoch_path = output / "epochs" / f"affine-{epoch+1:03d}.pt"
            export(epoch_path, model.maps(), method="adamw",
                fingerprint=collection["fingerprint"], metadata=meta, optimizer_steps=report["optimizer_steps"])
            if dev["loss"] <= best_loss:
                best_loss = dev["loss"]
                report["checkpoint"] = dict(path=str(epoch_path.relative_to(output)),
                                            sha256=sha(epoch_path), epoch=epoch + 1)
            seen, total = 0, 0.
            checkpoint(epoch + 1, seen, total)
            print(f"AdamW epoch {epoch+1}/{recipe['epochs']}: development={dev['loss']:.8g}", flush=True)
        verify_files(context["code_hashes"])
        best_model, best_payload = load_mapper(output / report["checkpoint"]["path"], collection["fingerprint"])
        export(output / "affine.pt", best_model.maps(), method="adamw", fingerprint=collection["fingerprint"],
               metadata=best_payload["metadata"], optimizer_steps=best_payload["optimizer_steps"])
        report["checkpoint"].update(path="affine.pt", sha256=sha(output / "affine.pt"))
        report["status"] = "complete"
    except BaseException as exc:
        report.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report.update(seconds=prior_seconds + time.perf_counter() - started, peak_process_memory_bytes=peak_memory_bytes())
        write_json(output / "train_report.json", report)
        write_json(output / "progress.json", dict(status=report["status"],
            completed_epochs=report["completed_epochs"], epochs=recipe["epochs"],
            optimizer_steps=report["optimizer_steps"], total_optimizer_steps=updates,
            seconds=report["seconds"]))
    return report


def load_comparable(directory, context, collection):
    directory = Path(directory).resolve()
    report = read_json(directory / "train_report.json")
    cmp = recipe_module(context["config"])
    if report.get("status") != "complete":
        raise ValueError("completed AdamW training required")
    if report.get("schema") == "linear_transfer.adamw.v1":
        if report["collection_fingerprint"] != collection["fingerprint"]:
            raise ValueError("AdamW dataset differs")
        protocol = Path(report["stats_run"]) / "protocol.json"
        if (sha(protocol) != report["protocol_sha256"] or read_json(protocol) != context or
            report["scope"] != collection["scope"]):
            raise ValueError("AdamW protocol differs")
        if report["completed_epochs"] != report["config"]["epochs"]:
            raise ValueError("incomplete AdamW epoch coverage")
        if collection["scope"] != "smoke" and report["config"] != cmp.recipe():
            raise ValueError("AdamW recipe differs")
        row = report["checkpoint"]
        p = directory / row["path"]
        if sha(p) != row["sha256"]:
            raise ValueError("AdamW checkpoint hash mismatch")
        best = min(report["history"], key=lambda h: (h["validation"]["loss"], -h["epoch"]))
        if best["epoch"] != row["epoch"]:
            raise ValueError("AdamW checkpoint selection mismatch")
        model, payload = load_mapper(p, collection["fingerprint"])
        if (payload["fit_method"] != "adamw" or payload["metadata"]["epoch"] != row["epoch"] or
            payload["metadata"]["config"] != report["config"] or
            payload["optimizer_steps"] != best["optimizer_steps"]):
            raise ValueError("AdamW export/report mismatch")
    else:
        if report.get("comparison_protocol") != "test10.affine_comparable.v1" or report.get("config") != cmp.recipe():
            raise ValueError("historical AdamW comparison recipe mismatch")
        c = report["collection"]
        if (collection["scope"] != "full_selected_manifest" or not collection["legacy_fingerprint"] or
            c["fingerprint"] != collection["legacy_fingerprint"] or c.get("source_index_sha256") != collection["source_index_sha256"]):
            raise ValueError("historical AdamW was fit on different observations")
        if report.get("completed_epochs") != 30:
            raise ValueError("historical AdamW did not complete 30 epochs")
        row = report["models"]["affine"]
        p = directory / row["checkpoint"]
        if sha(p) != row["sha256"]:
            raise ValueError("historical AdamW checksum mismatch")
        best = min(report["history"], key=lambda h: (h["validation"]["loss"], -h["epoch"]))
        if best["epoch"] != row["epoch"]:
            raise ValueError("historical AdamW epoch selection mismatch")
        payload = torch.load(p, map_location="cpu", weights_only=True)
        if (payload.get("schema") != "test10.trained_translator.v1" or payload.get("method") != "affine" or
            payload.get("preset") != "linear" or payload.get("training_fingerprint") != c["fingerprint"] or
            payload.get("state_pair_schema") != "cmmt.prepared_handoff_case.v2" or
            payload.get("optimizer_steps") != row["optimizer_steps"] or payload.get("epoch") != row["epoch"] or
            row["optimizer_steps"] != row["epoch"] * math.ceil(collection["counts"]["fit"]["records"] / 64)):
            raise ValueError("historical AdamW payload/report mismatch")
        model = StateMapper()
        if any(v.dtype != torch.float32 for v in payload["state_dict"].values()):
            raise ValueError("historical AdamW must use FP32 weights")
        model.load_state_dict(payload["state_dict"], strict=True)
        for tensor in model.parameters():
            if not torch.isfinite(tensor).all():
                raise ValueError("nonfinite AdamW weights")
        model.eval()
    return model, dict(directory=str(directory), checkpoint_sha256=sha(p),
        report_sha256=sha(directory / "train_report.json"), selected_epoch=row["epoch"],
        scope=collection["scope"], formal_recipe=report["config"] == cmp.recipe())
