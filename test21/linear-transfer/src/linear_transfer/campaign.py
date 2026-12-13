"""Sequential, locked experiment runner with machine-checkable completion gates."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

import torch

from .common import ROOT, read_json, write_json, environment, sha, digest, source_hashes
from .data import load_config, catalog
from .pipeline import load_run, load_selection


def timestamp():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def current_inputs():
    datasets, code = {}, source_hashes()
    for name in ("lvos", "mose"):
        config_path = ROOT / "configs" / f"{name}.json"
        cfg = load_config(config_path)
        torch.set_num_threads(cfg["threads"])
        collection = catalog(cfg)
        datasets[name] = dict(config=cfg, config_sha256=sha(config_path),
            fingerprint=collection["fingerprint"], counts=collection["counts"],
            catalog_sha256=digest(collection),
            index_sha256=collection["source_index_sha256"],
            download_manifest_sha256=collection["download_manifest_sha256"])
        code.update(source_hashes([Path(cfg["translator_repo"]) / "src"]))
        for f in Path(cfg["test10_dir"]).glob("*.py"):
            code[str(f)] = sha(f)
    for name in ("run.sh", "setup.sh", "requirements.txt"):
        code[str(ROOT / name)] = sha(ROOT / name)
    for path in (ROOT / "tests").glob("*.py"):
        code[str(path)] = sha(path)
    return dict(environment=environment(), datasets=datasets, code_hashes=code)


def command(*args):
    return [sys.executable, "-m", "linear_transfer", *map(str, args)]


def child_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def preflight(output):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("preflight output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    result = dict(status="checking", created_at=timestamp(), checks={})
    write_json(output / "preflight.json", result)
    try:
        free = shutil.disk_usage(ROOT).free
        if free < 10 * 1024**3:
            raise ValueError("at least 10 GiB free space is required for runs and checkpoints")
        result["inputs"] = current_inputs()
        result["free_disk_bytes"] = free
        steps = [("tests", command("test"))] + [(f"diagnose_{d}", command("diagnose", "--config",
            ROOT / "configs" / f"{d}.json", "--output", output / f"{d}-diagnostics.json")) for d in ("lvos", "mose")]
        for name, argv in steps:
            log = output / f"{name}.log"
            with log.open("w") as stream:
                completed = subprocess.run(argv, cwd=ROOT, env=child_env(), stdout=stream, stderr=subprocess.STDOUT)
            result["checks"][name] = dict(exit_code=completed.returncode, log=str(log), sha256=sha(log))
            if completed.returncode:
                raise ValueError(f"preflight {name} failed; see {log}")
            print(f"preflight {name}: passed", flush=True)
        if current_inputs() != result["inputs"]:
            raise ValueError("code/environment/data changed during preflight")
        result["status"] = "ready"
    except BaseException as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result["finished_at"] = timestamp()
        write_json(output / "preflight.json", result)
    print(f"ready: {output / 'preflight.json'}", flush=True)
    return result


def build_stages(directory, smoke_videos=None):
    stages = []
    for dataset in ("lvos", "mose"):
        fit = directory / f"{dataset}-fit"
        argv = command("fit", "--config", ROOT / "configs" / f"{dataset}.json", "--output", fit, "--resume")
        if smoke_videos:
            argv += ["--smoke-videos", str(smoke_videos)]
        stages.append(dict(name=f"{dataset}.fit", kind="fit", dataset=dataset, output=str(fit), argv=argv))
        out = directory / f"{dataset}-closed-form-evaluation"
        stages.append(dict(name=f"{dataset}.closed_form_evaluation", kind="evaluate", dataset=dataset, output=str(out),
            argv=command("evaluate", "--selection", fit / "selection", "--output", out, "--resume")))
    return stages


def verify_stage(stage, directory, scope):
    dataset, out = stage["dataset"], Path(stage["output"])
    context, collection, stats = load_run(directory / f"{dataset}-fit")
    if collection["scope"] != scope:
        raise ValueError("campaign scope mismatch")
    if stage["kind"] == "fit":
        load_selection(out / "selection")
        return
    result = read_json(out / "metrics.json")
    if result["status"] != "complete" or result["scope"] != scope or set(result["metrics"]) != {"fit", "development"}:
        raise ValueError("evaluation is incomplete or has the wrong scope")
    selection = directory / f"{dataset}-fit" / "selection" / "selection.json"
    if (result["collection_fingerprint"] != collection["fingerprint"] or
        result["selection_sha256"] != sha(selection) or sha(out / "metrics.csv") != result["metrics_csv_sha256"]):
        raise ValueError("evaluation artifact identity mismatch")
    expected_methods = {"direct", "ols", "ridge"}
    for split, methods in result["metrics"].items():
        if set(methods) != expected_methods:
            raise ValueError("missing evaluation methods")
        for heads in methods.values():
            if set(heads) != {"spatial", "pointer"}:
                raise ValueError("missing component metrics")
            for head, precisions in heads.items():
                if set(precisions) != {"fp64", "fp32", "handoff"}:
                    raise ValueError("missing precision metrics")
                for value in precisions.values():
                    if value["observations"] != stats[split][head].n or not math.isfinite(value["mse"]):
                        raise ValueError("evaluation observation coverage/nonfinite MSE")


def recover_selection(stage):
    if stage["kind"] != "fit":
        return None
    run = Path(stage["output"])
    selection = run / "selection"
    if selection.exists() and any(selection.iterdir()) and not (selection / "selection.json").exists():
        load_run(run)
        archived = run / f"selection-interrupted-{uuid.uuid4().hex[:8]}"
        selection.rename(archived)
        return str(archived)
    return None


def read_progress(stage):
    out = Path(stage["output"])
    paths = list((out / "stats").glob("*.progress.json")) if stage["kind"] == "fit" else [out / "progress.json"]
    return {str(p.relative_to(out)): read_json(p) for p in paths if p.is_file()}


def write_summary(directory, plan, state):
    rows = []
    for dataset in ("lvos", "mose"):
        result = read_json(directory / f"{dataset}-closed-form-evaluation" / "metrics.json")
        for split, methods in result["metrics"].items():
            for head in ("spatial", "pointer"):
                for precision in ("fp64", "fp32", "handoff"):
                    row = dict(dataset=dataset, split=split, head=head, precision=precision)
                    for method in ("direct", "ols", "ridge"):
                        v = methods[method][head][precision]
                        row[f"{method}_mse"] = v["mse"]
                        row[f"{method}_normalized_mse"] = v["normalized_mse"]
                    row["ridge_minus_direct_mse"] = row["ridge_mse"] - row["direct_mse"]
                    rows.append(row)
    with (directory / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines = ["# 선형 메모리 상태 복원 실험", "", f"- 범위: {plan['scope']}",
        "- 기존 state-pair로 OLS/Ridge 계수 계산; AdamW 재학습 없음", "- Dataset별 독립 적합, fit/development 기록 균등 가중치",
        "- 아래 값은 development 상태 MSE이며 낮을수록 좋다.",
        "- VOS 분할 품질 및 J&F 비열등성은 평가하지 않았다.", "",
        "| Dataset | 성분 | 정밀도 | Direct | OLS | Ridge | Ridge−Direct |",
        "|---|---|---|---:|---:|---:|---:|"]
    for r in rows:
        if r["split"] == "development" and r["precision"] == "handoff":
            lines.append(f"| {r['dataset']} | {r['head']} | handoff | " +
                " | ".join(f"{r[k]:.8g}" for k in ("direct_mse", "ols_mse", "ridge_mse", "ridge_minus_direct_mse")) + " |")
    lines += ["", "## 실행 비용", "", "재시도를 포함한 단계별 실제 경과 시간이다. Pair 생성 비용은 포함하지 않는다.", "",
              "| 단계 | 초 |", "|---|---:|"]
    for stage in plan["stages"]:
        seconds = sum(a.get("seconds", 0.) for a in state["stages"][stage["name"]]["attempts"])
        lines.append(f"| {stage['name']} | {seconds:.3f} |")
    (directory / "summary.md").write_text("\n".join(lines) + "\n")


def run(directory, ready_path, *, resume=False, smoke_videos=None):
    directory, ready_path = Path(directory).resolve(), Path(ready_path).resolve()
    if not directory.is_relative_to(ROOT / "runs"):
        raise ValueError("campaign output must be inside linear-transfer/runs")
    if smoke_videos is not None and smoke_videos < 1:
        raise ValueError("smoke video count must be positive")
    (ROOT / "runs").mkdir(exist_ok=True)
    with (ROOT / "runs" / ".campaign.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another campaign is running; use campaign status") from exc
        ready = read_json(ready_path)
        if ready.get("status") != "ready" or ready["inputs"] != current_inputs():
            raise ValueError("preflight is missing, failed or stale; create a new preflight")
        plan = dict(scope="smoke" if smoke_videos else "full_selected_manifest",
            smoke_videos=smoke_videos, experiment="closed_form_state_reconstruction", methods=["direct", "ols", "ridge"],
            preflight=str(ready_path), preflight_sha256=sha(ready_path), inputs=ready["inputs"],
            stages=build_stages(directory, smoke_videos))
        occupied = directory.exists() and any(directory.iterdir())
        if occupied:
            if not resume or read_json(directory / "plan.json") != plan:
                raise ValueError("resume requires the same campaign plan and preflight")
            state = read_json(directory / "state.json")
        else:
            directory.mkdir(parents=True, exist_ok=True)
            write_json(directory / "plan.json", plan)
            state = dict(status="ready", stages={s["name"]: dict(status="pending", attempts=[]) for s in plan["stages"]}, recoveries=[])
        state.update(status="running", pid=os.getpid(), child_pid=None, updated_at=timestamp())
        state.pop("error", None)
        child = None
        previous_signal = signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))
        try:
            for stage in plan["stages"]:
                entry = state["stages"][stage["name"]]
                if entry["status"] == "complete":
                    verify_stage(stage, directory, plan["scope"])
                    continue
                recovered = recover_selection(stage)
                if recovered:
                    state["recoveries"].append(dict(stage=stage["name"], preserved_directory=recovered))
                log = directory / "logs" / f"{stage['name']}.{len(entry['attempts'])+1:02d}.log"
                log.parent.mkdir(exist_ok=True)
                attempt = dict(started_at=timestamp(), log=str(log), argv=stage["argv"])
                entry["attempts"].append(attempt); entry["status"] = "running"
                state["current_stage"] = stage["name"]
                tick = time.perf_counter()
                print(f"start {stage['name']}: {log}", flush=True)
                try:
                    with log.open("w") as stream:
                        # Keep the lock alive in the worker if the supervisor is killed.
                        child = subprocess.Popen(stage["argv"], cwd=ROOT, env=child_env(),
                            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                            pass_fds=(lock.fileno(),))
                        state["child_pid"] = child.pid
                        while child.poll() is None:
                            state.update(updated_at=timestamp(), progress=read_progress(stage))
                            write_json(directory / "state.json", state)
                            time.sleep(5)
                        attempt["exit_code"] = child.returncode
                        if child.returncode:
                            raise ValueError(f"stage {stage['name']} failed ({child.returncode}); see {log}")
                    verify_stage(stage, directory, plan["scope"])
                    entry["status"] = "complete"
                    print(f"complete {stage['name']}", flush=True)
                finally:
                    attempt["seconds"] = time.perf_counter() - tick
                    attempt["finished_at"] = timestamp()
                state.update(child_pid=None, updated_at=timestamp())
                write_json(directory / "state.json", state)
            write_summary(directory, plan, state)
            state.update(status="complete", current_stage=None, progress={},
                summary_sha256=sha(directory / "summary.csv"), finished_at=timestamp())
        except BaseException as exc:
            if child and child.poll() is None:
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill(); child.wait()
            state.update(status="incomplete", error=f"{type(exc).__name__}: {exc}", child_pid=None)
            if state.get("current_stage"):
                state["stages"][state["current_stage"]]["status"] = "incomplete"
            raise
        finally:
            signal.signal(signal.SIGTERM, previous_signal)
            state["updated_at"] = timestamp()
            write_json(directory / "state.json", state)
    print(f"campaign complete: {directory / 'summary.md'}", flush=True)
    return state


def status(directory):
    directory = Path(directory).resolve()
    state = read_json(directory / "state.json")
    alive = False
    try:
        os.kill(state.get("pid", -1), 0) if state.get("pid", 0) > 0 else None
        alive = state.get("pid", 0) > 0
    except (ProcessLookupError, PermissionError):
        pass
    locked = False
    lock_path = ROOT / "runs" / ".campaign.lock"
    if lock_path.exists():
        with lock_path.open("r") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                locked = True
    return dict(directory=str(directory), recorded_status=state["status"],
        recorded_pid_exists=alive, campaign_lock_held=locked,
        pid=state.get("pid"), child_pid=state.get("child_pid"), current_stage=state.get("current_stage"),
        updated_at=state["updated_at"], progress=state.get("progress", {}), error=state.get("error"),
        stages={k: dict(status=v["status"], attempts=len(v["attempts"]),
                       last_log=v["attempts"][-1]["log"] if v["attempts"] else None) for k, v in state["stages"].items()})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("preflight"); pre.add_argument("--output", type=Path, required=True)
    runner = sub.add_parser("run")
    runner.add_argument("--directory", type=Path, required=True)
    runner.add_argument("--preflight", type=Path, required=True)
    runner.add_argument("--resume", action="store_true")
    runner.add_argument("--smoke-videos", type=int)
    stat = sub.add_parser("status"); stat.add_argument("--directory", type=Path, required=True)
    args = p.parse_args(argv)
    if args.command == "preflight":
        preflight(args.output)
    elif args.command == "status":
        print(json.dumps(status(args.directory), ensure_ascii=False, indent=2))
    else:
        run(args.directory, args.preflight, resume=args.resume,
            smoke_videos=args.smoke_videos)
