"""test18: independently route prompt memory into SAM 2.1 cross-attention K and V."""
import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import lru_cache
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np
import torch

from jf_eval import Sources, assemble
from unseen_eval import CHECKPOINTS, DATA, Video, continuations, rollout, summarize
from sam2.build_sam import build_sam2_video_predictor
from vos_memory_inspector.vos_metrics import load_official_metrics

HERE = Path(__file__).resolve().parent
REF = Path(os.environ["REVIEW_ROOT"])
PAIR = Path(os.environ["PAIR_ROOT"])
DATASETS = {"paper-puma": "pumavos", "full-m3": "m3vos"}
ARMS = ("TT", "RR", "RT", "TR")  # key first, value second
SMOKE = ("full-m3", "0005_open_cup_7", 1)
OUTPUT = HERE / "runs"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def reference(group, case):
    return REF / "runs/unseen" / group / PAIR.name / "cases" / f"{case['video']}_{case['object']}.json"


def preflight():
    manifest = read(REF / "cohorts.json")
    receipt = read(REF / "preflight.json")
    files = {name: REF / name for name in ("unseen_eval.py", "jf_eval.py", "cohorts.json")}
    for size in ("small", "large"):
        name = f"sam2.1_hiera_{size}.pt"
        files[name] = CHECKPOINTS / name
    hashes = {key: digest(path) for key, path in files.items()}
    assert all(hashes[k] == receipt[k] for k in hashes), "original artifact changed"
    for model, path in (("transformer", "train/paired_translators.pt"), ("ridge", "ridge.pth")):
        hashes[model] = digest(PAIR / path)
        assert hashes[model] == receipt[PAIR.name][model], model
    hashes["runner"] = result_code_hash()
    assert DATA.is_dir()
    for group, count in (("paper-puma", 26), ("full-m3", 530)):
        cases = manifest[group]["cases"]
        assert len({(c["video"], c["object"]) for c in cases}) == count == len(cases)
        for case in cases:
            r = read(reference(group, case))
            assert all(r[k] == case[k] for k in ("start", "end", "object", "video"))
            assert {k: v["switch"] for k, v in r["switches"].items()} == case["switches"]
    return manifest, hashes


def result_code_hash():
    source = "\n".join(inspect.getsource(fn) for fn in
                       (experiment, value_route, prompt_tokens))
    definitions = json.dumps({"arms": ARMS, "datasets": DATASETS}, sort_keys=True)
    return hashlib.sha256((definitions + "\n" + source).encode()).hexdigest()


def prompt_tokens(state):
    cond = state.is_conditioning[0, 0] & state.validity[0, 0]
    assert int(cond.sum()) == 1
    return state.spatial_memory[0, 0, cond].flatten(2).transpose(1, 2).contiguous()


@contextmanager
def value_route(model, key_state, value_state, steps):
    # Inject the K-arm state normally, preserving all target positional operations.
    # Only the pre-projection value prefix of the single conditioning record differs.
    expected = prompt_tokens(key_state).to(model.device)
    replacement = prompt_tokens(value_state).to(model.device)
    length = expected.shape[1]
    counts = defaultdict(int)
    def hook(layer, args):
        (values,) = args
        assert torch.equal(values[:, :length], expected), "unexpected prompt token order"
        counts[layer] += 1
        return (torch.cat((replacement.to(values.dtype), values[:, length:]), dim=1),)

    layers = model.memory_attention.layers
    with ExitStack() as stack:
        for layer in layers:
            handle = layer.cross_attn_image.v_proj.register_forward_pre_hook(hook)
            stack.callback(handle.remove)
        yield
    assert len(counts) == len(layers) and set(counts.values()) == {steps}, counts


def experiment(group, case, small, target, sources, metrics, smoke=False):
    original = read(reference(group, case))
    obj, start, end = case["object"], case["start"], case["end"]
    video = Video(DATASETS[group], case["video"])
    assert (obj, start, end) in video.objects()
    switches = case["switches"]
    _, states, _ = rollout(small, video, obj, start, max(switches.values()), set(switches.values()), metrics)
    output = {}
    for label, switch in switches.items():
        old = original["switches"][label]
        s = states[switch]
        assert s.frame_indices[s.is_conditioning & s.validity].tolist() == [start]
        # Neither mapping consumes native Large state. Reuse the public assembler.
        @lru_cache(None)
        def resolve(name):
            return sources.resolve(name, s, s)
        class Cached:
            device = sources.device
            def resolve(self, name, source, target_state):
                return resolve(name)
        cached = Cached()
        mappings = {k: assemble(k, (sp, "tf", "tf", "tf"), cached, s, s)
                    for k, sp in (("T", "tf"), ("R", "ridgenew"))}
        assert not torch.equal(prompt_tokens(mappings["T"]), prompt_tokens(mappings["R"]))
        last = min(end, switch+3) if smoke else end
        frames = list(range(switch+1, last+1))
        row = {"source": old["small"], "target": old["base"],
               "full_ridge": old["ridge"], "trace": {}, "trace_F": {}}
        arms = (*ARMS, "identity_T", "identity_R") if smoke else ARMS
        if not smoke:
            gt = [video.labels(f) for f in (switch, switch + 1)]
            visible = all(item is not None and np.any((item[0] == obj) & ~item[1]) for item in gt)
            row["both_tracked"] = bool(visible and old["last_visible"] == switch and
                all((old["trace"][key][0] or 0) >= .5 for key in ("small", "base")))
        for arm in arms:
            identity = arm.startswith("identity_")
            k, v = (arm[-1], arm[-1]) if identity else tuple(arm)
            with ExitStack() as stack:
                if k != v or identity:
                    stack.enter_context(value_route(target, mappings[k], mappings[v], len(frames)))
                scores = continuations(target, video, [(arm, mappings[k], [])],
                                       switch, obj, last, metrics)[arm]
            if arm == "TT":
                for i, frame in enumerate(frames):
                    expected = old["trace"]["transformer"][i]
                    assert (frame in scores) == (expected is not None)
                    if expected is not None:
                        assert abs(scores[frame][0] - expected) < 1e-9, (case, frame)
            row[arm] = summarize(scores, frames)
            scored_frames = [f for f in frames if f in scores and scores[f][2]]
            row[arm]["first30"] = summarize(scores, scored_frames[:30])
            row["trace"][arm] = [scores[f][0] if f in scores else None for f in frames]
            row["trace_F"][arm] = [scores[f][1] if f in scores else None for f in frames]
            scored = [f in scores and scores[f][2] for f in frames]
            if arm == "TT":
                row["scored"] = scored
            assert row["scored"] == scored, "arm scoring frames differ"
        if smoke:
            for k in ("T", "R"):
                assert row["identity_"+k] == row[k+k]
            assert row["TT"]["n"] == len(frames) == 3
            row.pop("source")
            row.pop("target")
        else:
            assert all(row[a]["n"] == old["base"]["n"] for a in (*ARMS, "source"))
            assert all(abs(row["TT"][m]-old["transformer"][m]) < 1e-9 for m in ("J","F","JF"))
        output[label] = row
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["preflight","smoke","run","summary"])
    args = p.parse_args()
    manifest, hashes = preflight()
    if args.action == "preflight":
        print("OK: two checkpoints, two mappings, evaluator and all 556 reference cases")
        return
    if args.action == "summary":
        report(manifest, hashes)
        return
    torch.cuda.set_per_process_memory_fraction(.9)
    def model(size, suffix):
        return build_sam2_video_predictor(f"configs/sam2.1/sam2.1_hiera_{suffix}.yaml",
                 str(CHECKPOINTS / f"sam2.1_hiera_{size}.pt"), device="cuda")
    small, target = model("small","s"), model("large","l")
    metrics, reason = load_official_metrics()
    if metrics is None:
        raise RuntimeError(reason)
    sources = Sources(torch.device("cuda"))
    smoke = args.action == "smoke"
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / ".run.lock").open("a") as lock, torch.inference_mode():
        # Runs share the global lock; smoke requires exclusive access.
        mode = fcntl.LOCK_EX if smoke else fcntl.LOCK_SH
        fcntl.flock(lock, mode | fcntl.LOCK_NB)
        for group in DATASETS:
            for case in manifest[group]["cases"]:
                if smoke and (group,case["video"],case["object"]) != SMOKE:
                    continue
                path = case_path(group, case) if not smoke else OUTPUT / "smoke.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.with_suffix(".lock").open("a") as case_lock:
                    try:
                        fcntl.flock(case_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if not smoke and path.exists():
                        load_case(path, hashes, case)
                        continue
                    result = experiment(group,case,small,target,sources,metrics,smoke)
                    save(path, dict(hashes=hashes,case=case,results=result))
                    print(group,case["video"],case["object"],flush=True)


def case_path(group, case):
    return OUTPUT / group / f"{case['video']}_{case['object']}.json"


def load_case(path, hashes, case):
    data = read(path)
    for key in sorted(data["hashes"].keys() | hashes.keys()):
        stored, expected = data["hashes"].get(key), hashes.get(key)
        if stored != expected:
            raise RuntimeError(f"{path}: mismatched hash key {key!r} "
                               f"(stored={stored}, expected={expected}); "
                               "move the incompatible case file aside before resuming")
    assert data["case"] == case and data["results"].keys() == case["switches"].keys()
    return data["results"]


def report(manifest, hashes):
    output = {}
    for group in DATASETS:
        by_video = defaultdict(list)
        for case in manifest[group]["cases"]:
            by_video[case["video"]].extend(load_case(case_path(group, case), hashes, case).values())
        tracked = {video: [r for r in rows if r["both_tracked"]] for video, rows in by_video.items()}
        output[group] = {
            "all": summarize_arms(by_video),
            "both_tracked": summarize_arms({v: rows for v, rows in tracked.items() if rows}),
        }
    save(OUTPUT / "summary.json", output)
    print(json.dumps(output,indent=2))


def clustered_stats(by_video, measure):
    """Case-weighted ratio of sums, resampling whole videos with shared indices."""
    groups = [rows for rows in by_video.values() if rows]
    if not groups:
        return dict(n=0, mean=None, ci95=None)
    counts = np.array([len(rows) for rows in groups])
    sums = np.array([sum(measure(row) for row in rows) for rows in groups])
    idx = np.random.default_rng(7).integers(len(groups), size=(5000, len(groups)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return dict(n=int(counts.sum()), mean=float(sums.sum() / counts.sum()),
                ci95=np.percentile(boot, [2.5, 97.5]).tolist())


def window_summary(by_video, arm, window):
    paired = defaultdict(list)
    for video, rows in by_video.items():
        for row in rows:
            if window == "first30":
                current, tt = row[arm][window], row["TT"][window]
                if current["n"] and tt["n"]:
                    paired[video].append((100 * current["JF"], 100 * tt["JF"]))
                continue
            lo, hi = window
            indices = [i for i, scored in enumerate(row["scored"])
                       if scored and lo <= i + 1 and (hi is None or i + 1 <= hi)]
            if indices:
                scores = []
                for key in (arm, "TT"):
                    scores.append(50 * np.mean([row["trace"][key][i] +
                                               row["trace_F"][key][i] for i in indices]))
                paired[video].append(scores)
    score = clustered_stats(paired, lambda pair: pair[0])
    delta = clustered_stats(paired, lambda pair: pair[0] - pair[1])
    return dict(n=score["n"], jf=score["mean"], minus_TT=delta["mean"],
                jf_delta_ci95=delta["ci95"])


def summarize_arms(by_video):
    rows = [r for group in by_video.values() for r in group]
    results = {}
    for arm in (*ARMS, "full_ridge"):
        score = clustered_stats(by_video, lambda r: 100 * r[arm]["JF"])
        delta = clustered_stats(by_video, lambda r: 100 * (r[arm]["JF"] - r["TT"]["JF"]))
        results[arm] = dict(n=score["n"], jf=score["mean"],
            minus_source=clustered_stats(by_video, lambda r: 100 * (r[arm]["JF"] - r["source"]["JF"]))["mean"],
            minus_target=clustered_stats(by_video, lambda r: 100 * (r[arm]["JF"] - r["target"]["JF"]))["mean"],
            minus_TT=delta["mean"], jf_delta_ci95=delta["ci95"])
        for threshold in (10, 20):
            def failed(row, key):
                return 100 * row["target"]["JF"] - 100 * row[key]["JF"] >= threshold
            failure = clustered_stats(by_video, lambda r: int(failed(r, arm)))
            change = clustered_stats(by_video, lambda r: int(failed(r, arm)) - int(failed(r, "TT")))
            counts = dict(failure_rate=failure["mean"], failure_rate_delta=change["mean"],
                failure_delta_ci95=change["ci95"],
                rescued=sum(failed(r, "TT") and not failed(r, arm) for r in rows),
                new_failures=sum(failed(r, arm) and not failed(r, "TT") for r in rows))
            if threshold == 10:
                results[arm].update(counts)
            else:
                results[arm]["threshold20"] = counts
        if arm in ("RT", "TR", "RR"):
            deltas = [100 * (r[arm]["JF"] - r["TT"]["JF"]) for r in rows]
            quantiles = np.percentile(deltas, [10, 50, 90]).tolist() if deltas else [None] * 3
            results[arm]["delta_distribution"] = dict(p10=quantiles[0], median=quantiles[1],
                p90=quantiles[2], abs_gt10=sum(abs(d) > 10 for d in deltas))
        if arm in ARMS:
            results[arm]["first30"] = window_summary(by_video, arm, "first30")
            results[arm]["time_bins"] = {
                name: window_summary(by_video, arm, bounds) for name, bounds in
                (("1-30", (1, 30)), ("31-100", (31, 100)),
                 ("101-300", (101, 300)), ("301+", (301, None)))}
    interaction = clustered_stats(by_video, lambda r:
        100 * (r["TT"]["JF"] + r["RR"]["JF"] - r["RT"]["JF"] - r["TR"]["JF"]))
    results["interaction"] = dict(n=interaction["n"], estimate=interaction["mean"], ci95=interaction["ci95"])
    return results


if __name__ == "__main__":
    main()
