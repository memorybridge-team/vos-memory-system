#!/usr/bin/env python3
"""Closed-form affine maps between SAM2.1 Small, Base+ and Large memory states.

Input is the shared state catalog on gpu-server (/workspace/states): each case holds the three
models' active memory for the same video, object, prompt and switch frame. The records come from
independent rollouts, so a map absorbs both the coordinate change and history differences.

Maps (row-vector convention, out = row @ W + b, every record and all 64x64 positions):
  S->B, S->L  spatial: affine (64) | affine_mean (128) | conv3 (576) | conv3_mean (640)
  B->L        spatial: affine (64) | affine_mean (128)
  all pairs   pointer: affine (256) | pointer_mean (320 = pointer + spatial mean)
Each map is fitted once over all records ("shared") and separately for conditioning and recent
records ("split"). 3x3 patches use zero padding and (dy, dx, channel) order as linear_spatial.py.

Sufficient statistics are FP64 raw sums on the GPU. Centering, the solve (lambda = alpha *
trace(G) / d, minimum-norm OLS for alpha 0) and development selection (relative tie 1e-8 ->
smaller alpha) reuse linear_transfer.regression unchanged.
"""
import argparse
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from linear_transfer.regression import Affine, Moments, per_feature_sse, select_alpha, solve  # noqa: E402

MODELS = {"S": "small", "B": "base_plus", "L": "large"}
OFFSETS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
ALPHAS = [0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0]
GROUPS = ("cond", "rest")
SPLITS = {
    "development": lambda r: (r.get("case") or {}).get("paired_split") == "development",
    "fit": lambda r: (r.get("case") or {}).get("paired_split") == "fit",
    "mose_validation": lambda r: r["dataset"] == "MOSEv2" and r["official_split"] == "validation",
    "m3vos": lambda r: r["dataset"] == "M3VOS",
    "pumavos": lambda r: r["dataset"] == "PUMaVOS",
    "vost": lambda r: r["dataset"] == "VOST",
}
C, H, W = 64, 64, 64
SPATIAL = {  # design columns without the bias column
    "S": dict(dim=641, bias=640, candidates={
        "affine": list(range(256, 320)),
        "affine_mean": list(range(256, 320)) + list(range(576, 640)),
        "conv3": list(range(576)),
        "conv3_mean": list(range(640))}),
    "B": dict(dim=129, bias=128, candidates={
        "affine": list(range(64)),
        "affine_mean": list(range(128))}),
}
POINTER = dict(dim=321, bias=320, candidates={"affine": list(range(256)), "pointer_mean": list(range(320))})
PAIRS = {  # pair: (source, target, spatial target columns in the source's cross sums)
    "S2B": ("S", "B", slice(0, 64)),
    "S2L": ("S", "L", slice(64, 128)),
    "B2L": ("B", "L", slice(0, 64)),
}
POINTER_COLUMNS = {"S2B": slice(0, 256), "S2L": slice(256, 512), "B2L": slice(0, 256)}


def video_id(row):
    return (row.get("alignment") or row.get("large_alignment"))["video_id"]


def catalog_splits(catalog):
    rows = json.loads(Path(catalog).read_text())
    splits = {name: sorted((r for r in rows if rule(r)), key=lambda r: r["relative"]) for name, rule in SPLITS.items()}
    names = [r["relative"] for rows_ in splits.values() for r in rows_]
    if len(names) != len(set(names)) or len(names) != len(rows):
        raise ValueError("splits must partition the catalog")
    fit_videos = {(r["dataset"], video_id(r)) for r in splits["fit"]}
    for name, rows_ in splits.items():
        if name != "fit" and fit_videos & {(r["dataset"], video_id(r)) for r in rows_}:
            raise ValueError(f"video overlap between fit and {name}")
    return splits


class Cases(torch.utils.data.Dataset):
    """One case: valid records of all three models, sha256-verified, same record layout."""

    def __init__(self, rows, root):
        self.rows, self.root = rows, Path(root)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        states, digests = {}, {}
        for key, model in MODELS.items():
            path = self.root / row[model]
            data = path.read_bytes()
            expected = Path(str(path) + ".sha256").read_text().split()[0]
            actual = hashlib.sha256(data).hexdigest()
            if actual != expected:
                raise ValueError(f"sha256 mismatch: {path}")
            envelope = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
            if envelope.get("schema_version") != "cmmt.model_state.v1":
                raise ValueError(f"unexpected envelope: {path}")
            states[key], digests[key] = envelope["canonical_state"], actual
        ref = states["S"]
        for key, state in states.items():
            for name in ("frame_indices", "validity", "is_conditioning"):
                if not torch.equal(getattr(state, name), getattr(ref, name)):
                    raise ValueError(f"record layout differs ({key} {name}): {row['relative']}")
            if int(state.switch_frame) != int(ref.switch_frame):
                raise ValueError(f"switch differs: {row['relative']}")
            if state.spatial_memory.dtype != torch.bfloat16 or state.object_pointer.dtype != torch.float32:
                raise ValueError(f"handoff dtype differs: {row['relative']}")
            if tuple(state.spatial_memory.shape[-3:]) != (C, H, W) or state.object_pointer.shape[-1] != 256:
                raise ValueError(f"state shape differs: {row['relative']}")
        valid = ref.validity[0, 0]
        if not valid.any():
            raise ValueError(f"no valid record: {row['relative']}")
        out = dict(index=index, cond=ref.is_conditioning[0, 0][valid].clone(), digests=digests)
        for key, state in states.items():
            out["x" + key] = state.spatial_memory[0, 0][valid].contiguous()
            out["p" + key] = state.object_pointer[0, 0][valid].contiguous()
        return out


def shifted_design(x):
    """[k,C,H,W] -> [k*H*W, 9*C]; rows (record, h, w), columns (dy, dx, channel), zero padding."""
    k, c, h, w = x.shape
    pad = F.pad(x, (1, 1, 1, 1))
    a = torch.empty(k, h, w, 9, c, dtype=x.dtype, device=x.device)
    for i, (dy, dx) in enumerate(OFFSETS):
        a[:, :, :, i] = pad[:, :, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w].permute(0, 2, 3, 1)
    return a.reshape(k * h * w, 9 * c)


def rows_of(x):
    return x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])


class Sums:
    """FP64 raw sums per record group. S_sp_xx holds only its upper block triangle until finalize."""

    SHAPES = dict(S_sp_xx=(641, 641), S_sp_xy=(641, 128), B_sp_xx=(129, 129), B_sp_xy=(129, 64),
                  S_pt_xx=(321, 321), S_pt_xy=(321, 512), B_pt_xx=(321, 321), B_pt_xy=(321, 256),
                  yy_B_sp=(64, 64), yy_L_sp=(64, 64), yy_B_pt=(256, 256), yy_L_pt=(256, 256))

    def __init__(self, device, no_object=None):
        self.device = device
        self.t = {g: {k: torch.zeros(s, dtype=torch.float64, device=device) for k, s in self.SHAPES.items()} for g in GROUPS}
        self.records = {g: 0 for g in GROUPS}
        # Records whose pointer is the model's learned no-object pointer (decoder judged the object absent).
        self.no_object = {k: v.to(device=device, dtype=torch.float64) for k, v in (no_object or {}).items()}
        self.no_object_records = {g: {k: 0 for k in self.no_object} for g in GROUPS}

    def update(self, group, xS, xB, xL, pS, pB, pL):
        t = self.t[group]
        k, c, h, w = xS.shape
        hw, n = h * w, k * h * w
        a = shifted_design(xS)
        a_rec = a.view(k, hw, 9 * c).sum(1)
        mS, mB = xS.mean((2, 3)), xB.mean((2, 3))
        xx = t["S_sp_xx"]
        for i in range(9):
            xx[i * c:(i + 1) * c, i * c:9 * c] += a[:, i * c:(i + 1) * c].T @ a[:, i * c:]
        xx[:9 * c, 9 * c:10 * c] += a_rec.T @ mS
        xx[:9 * c, 640] += a_rec.sum(0)
        xx[9 * c:10 * c, 9 * c:10 * c] += hw * (mS.T @ mS)
        xx[9 * c:10 * c, 640] += hw * mS.sum(0)
        xx[640, 640] += n
        y = torch.cat((rows_of(xB), rows_of(xL)), 1)
        y_rec = y.view(k, hw, 2 * c).sum(1)
        t["S_sp_xy"][:9 * c] += a.T @ y
        t["S_sp_xy"][9 * c:10 * c] += mS.T @ y_rec
        t["S_sp_xy"][640] += y_rec.sum(0)
        t["yy_B_sp"] += y[:, :c].T @ y[:, :c]
        t["yy_L_sp"] += y[:, c:].T @ y[:, c:]
        del a
        ones = torch.ones(n, 1, dtype=xS.dtype, device=xS.device)
        db = torch.cat((y[:, :c], mB.repeat_interleave(hw, 0), ones), 1)
        t["B_sp_xx"] += db.T @ db
        t["B_sp_xy"] += db.T @ y[:, c:]
        ones = torch.ones(k, 1, dtype=xS.dtype, device=xS.device)
        dp = torch.cat((pS, mS, ones), 1)
        t["S_pt_xx"] += dp.T @ dp
        t["S_pt_xy"] += dp.T @ torch.cat((pB, pL), 1)
        dp = torch.cat((pB, mB, ones), 1)
        t["B_pt_xx"] += dp.T @ dp
        t["B_pt_xy"] += dp.T @ pL
        t["yy_B_pt"] += pB.T @ pB
        t["yy_L_pt"] += pL.T @ pL
        self.records[group] += k

    def add_case(self, item):
        cond = item["cond"].to(self.device)
        tensors = {k: item[k].to(self.device, non_blocking=True).double() for k in ("xS", "xB", "xL", "pS", "pB", "pL")}
        for group, mask in (("cond", cond), ("rest", ~cond)):
            if mask.any():
                self.update(group, *(tensors[k][mask] for k in ("xS", "xB", "xL", "pS", "pB", "pL")))
                for key, ref in self.no_object.items():
                    gap = (tensors["p" + key][mask] - ref).norm(dim=1)
                    self.no_object_records[group][key] += int((gap < 1e-3 * ref.norm()).sum())

    def payload(self):
        out = {}
        for g in GROUPS:
            out[g] = {k: v.detach().cpu().clone() for k, v in self.t[g].items()}
            u = out[g]["S_sp_xx"]
            out[g]["S_sp_xx"] = torch.triu(u) + torch.triu(u, 1).T
        return dict(sums=out, records=dict(self.records), no_object_records=json.loads(json.dumps(self.no_object_records)))

    def load(self, payload):
        for g in GROUPS:
            for k, v in payload["partial"][g].items():
                self.t[g][k].copy_(v.to(self.device))
        self.records = dict(payload["records"])
        self.no_object_records = json.loads(json.dumps(payload["no_object_records"]))

    def partial(self):
        return {g: {k: v.detach().cpu().clone() for k, v in self.t[g].items()} for g in GROUPS}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    torch.save(value, tmp)
    os.replace(tmp, path)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False) + "\n")
    os.replace(tmp, path)


def accumulate(args):
    run = Path(args.run)
    splits = catalog_splits(args.catalog)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    plan = dict(catalog=str(Path(args.catalog).resolve()), catalog_sha256=hashlib.sha256(Path(args.catalog).read_bytes()).hexdigest(),
                state_root=str(Path(args.root).resolve()), limit=args.limit, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                splits={k: len(v) for k, v in splits.items()}, torch=torch.__version__)
    plan_path = run / "plan.json"
    if plan_path.exists():
        old = json.loads(plan_path.read_text())
        if {k: old.get(k) for k in ("catalog_sha256", "limit", "splits")} != {k: plan[k] for k in ("catalog_sha256", "limit", "splits")}:
            raise ValueError("accumulation plan changed; use a new run folder")
    write_json(plan_path, plan)
    no_object = {key: torch.load(Path(args.checkpoints) / f"sam2.1_hiera_{model}.pt", map_location="cpu",
                                 weights_only=True)["model"]["no_obj_ptr"][0] for key, model in MODELS.items()}
    for name in args.splits.split(","):
        rows = splits[name][:args.limit] if args.limit else splits[name]
        final = run / "stats" / f"{name}.pt"
        if final.exists():
            print(name, "complete", flush=True)
            continue
        check = run / "stats" / f"{name}.checkpoint.pt"
        sums, done, digests, elapsed = Sums(device, no_object), 0, [], 0.
        if check.exists():
            saved = torch.load(check, map_location="cpu", weights_only=False)
            if saved["rows"] != [r["relative"] for r in rows[:saved["done"]]]:
                raise ValueError("checkpoint rows differ")
            sums.load(saved)
            done, digests, elapsed = saved["done"], saved["digests"], saved["seconds"]
        offset = done
        loader = torch.utils.data.DataLoader(Cases(rows[done:], args.root), batch_size=None, shuffle=False,
                                             num_workers=args.workers, prefetch_factor=4 if args.workers else None,
                                             pin_memory=device.type == "cuda")
        start = time.monotonic()
        for item in loader:
            row = rows[done]
            if offset + int(item["index"]) != done:
                raise RuntimeError("out-of-order case")
            sums.add_case(item)
            digests.append([row["relative"], item["digests"]["S"], item["digests"]["B"], item["digests"]["L"]])
            done += 1
            if done % args.checkpoint == 0 or done == len(rows):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                seconds = elapsed + time.monotonic() - start
                save(check, dict(partial=sums.partial(), records=sums.records, no_object_records=sums.no_object_records,
                                 done=done, digests=digests, seconds=seconds, rows=[r["relative"] for r in rows[:done]]))
                write_json(run / "stats" / f"{name}.progress.json", dict(split=name, done=done, total=len(rows), seconds=seconds,
                                                                     records=sums.records, unix_time=time.time()))
                print(name, done, "/", len(rows), f"{seconds:.0f}s", flush=True)
        if done != len(rows):
            raise RuntimeError("loader ended early")
        payload = sums.payload()
        payload.update(split=name, cases=len(rows), videos=len({(r["dataset"], video_id(r)) for r in rows}),
                       datasets=sorted({r["dataset"] for r in rows}), digests=digests,
                       input_digest=hashlib.sha256(json.dumps(digests).encode()).hexdigest(),
                       seconds=elapsed + time.monotonic() - start)
        save(final, payload)
        check.unlink(missing_ok=True)
        print(name, "complete", f"{payload['seconds']:.0f}s", flush=True)


# ---------------------------------------------------------------- solve

def moments(xx, xy, yy, idx, bias, cols):
    n = float(xx[bias, bias])
    if n < 1:
        return None
    idx = torch.as_tensor(idx)
    mx, my = xx[idx, bias] / n, xy[bias, cols] / n
    m = Moments(len(idx), len(my))
    m.n = int(round(n))
    m.mx, m.my = mx.clone(), my.clone()
    m.xx = xx[idx][:, idx] - n * torch.outer(mx, mx)
    m.xy = xy[idx][:, cols] - n * torch.outer(mx, my)
    m.yy = yy.diagonal() - n * my.square()
    return m


def merged(parts):
    total = None
    for part in parts:
        if part is None:
            continue
        if total is None:
            total = Moments(len(part.mx), len(part.my))
        total.merge(part)
    return total


def stats_for(sums, pair, component, candidate, group):
    src, dst, cols = PAIRS[pair]
    if component == "spatial":
        spec = SPATIAL[src]
        xx, xy, yy = sums[group][f"{src}_sp_xx"], sums[group][f"{src}_sp_xy"], sums[group][f"yy_{dst}_sp"]
    else:
        spec = POINTER
        xx, xy, yy = sums[group][f"{src}_pt_xx"], sums[group][f"{src}_pt_xy"], sums[group][f"yy_{dst}_pt"]
        cols = POINTER_COLUMNS[pair]
    idx = spec["candidates"][candidate] if candidate != "direct" else spec["candidates"]["affine"]
    return moments(xx, xy, yy, idx, spec["bias"], cols)


def split_metrics(parts, models):
    """Pooled and per-group MSE/R^2 (R^2 around the split's own pooled mean)."""
    out, sse_total, n_total = {}, 0., 0
    pooled = merged(parts.values())
    for group, stats in parts.items():
        if stats is None:
            continue
        sse = per_feature_sse(stats, models[group])
        sst = float(stats.yy.sum())
        out[f"r2_{group}"] = 1 - float(sse.sum()) / sst if sst > 0 else None
        out[f"mse_{group}"] = float(sse.sum()) / (stats.n * len(stats.my))
        out[f"observations_{group}"] = stats.n
        sse_total += float(sse.sum())
        n_total += stats.n
    out["mse"] = sse_total / (n_total * len(pooled.my))
    out["r2"] = 1 - sse_total / float(pooled.yy.sum())
    out["target_rms2"] = pooled.rms2()
    return out


def identity(stats):
    d = len(stats.my)
    return Affine(torch.eye(d, dtype=torch.float64), torch.zeros(d, dtype=torch.float64), dict(direct=True))


def padded(model, component, candidate, src):
    """Export as full design rows: spatial 640 (3x3 patches + mean), pointer 320 (pointer + mean)."""
    if component == "spatial":
        spec, size = SPATIAL["S"], 640
        if src == "B":  # B design is [center(64), mean(64)] -> embed into the S layout.
            idx = {"affine": list(range(256, 320)), "affine_mean": list(range(256, 320)) + list(range(576, 640))}[candidate]
        else:
            idx = spec["candidates"][candidate]
    else:
        size, idx = 320, POINTER["candidates"][candidate]
    weight = torch.zeros(size, model.weight.shape[1], dtype=torch.float64)
    weight[torch.as_tensor(idx)] = model.weight
    return dict(weight=weight, bias=model.bias.clone())


def solve_all(args):
    run = Path(args.run)
    stats = {}
    for path in sorted((run / "stats").glob("*.pt")):
        if path.name.endswith(".checkpoint.pt"):
            continue
        payload = torch.load(path, map_location="cpu", weights_only=False)
        stats[payload["split"]] = payload
    if "fit" not in stats or "development" not in stats:
        raise ValueError("fit and development statistics required")
    order = [s for s in SPLITS if s in stats]
    jobs = []
    for pair, (src, dst, _) in PAIRS.items():
        for candidate in SPATIAL[src]["candidates"]:
            jobs.append((pair, "spatial", candidate))
        for candidate in POINTER["candidates"]:
            jobs.append((pair, "pointer", candidate))
    results, export = [], {}
    started = time.monotonic()
    for pair, component, candidate in jobs:
        src = PAIRS[pair][0]
        fit = {g: stats_for(stats["fit"]["sums"], pair, component, candidate, g) for g in GROUPS}
        dev = {g: stats_for(stats["development"]["sums"], pair, component, candidate, g) for g in GROUPS}
        fit["shared"], dev["shared"] = merged([fit["cond"], fit["rest"]]), merged([dev["cond"], dev["rest"]])
        fit_rms2 = fit["shared"].rms2()
        chosen, sweep = {}, {}
        for group in ("shared", "cond", "rest"):
            rows = []
            for alpha in ALPHAS:
                model = solve(fit[group], alpha)
                sse = per_feature_sse(dev[group], model)
                rows.append(dict(alpha=alpha, development_mse=float(sse.sum()) / (dev[group].n * len(dev[group].my)),
                                 fit_mse=float(per_feature_sse(fit[group], model).sum()) / (fit[group].n * len(fit[group].my)),
                                 lambda_value=model.diagnostics["lambda_value"], rank=model.diagnostics["rank"],
                                 retained_condition=model.diagnostics["retained_condition"], model=model))
            best = select_alpha(rows)
            chosen[group] = best["model"]
            sweep[group] = [{k: v for k, v in r.items() if k != "model"} for r in rows]
        entry = dict(pair=pair, component=component, candidate=candidate, sweep=sweep,
                     alpha={g: chosen[g].diagnostics["alpha"] for g in chosen},
                     lambda_value={g: chosen[g].diagnostics["lambda_value"] for g in chosen},
                     input_dim=len(fit["shared"].mx), metrics={})
        for split in order:
            parts = {g: stats_for(stats[split]["sums"], pair, component, candidate, g) for g in GROUPS}
            entry["metrics"][split] = dict(
                shared=split_metrics(parts, {g: chosen["shared"] for g in GROUPS}),
                split=split_metrics(parts, {g: chosen[g] for g in GROUPS}))
            entry["metrics"][split]["shared"]["normalized_mse"] = entry["metrics"][split]["shared"]["mse"] / fit_rms2
            entry["metrics"][split]["split"]["normalized_mse"] = entry["metrics"][split]["split"]["mse"] / fit_rms2
            if candidate == "affine":
                direct = split_metrics(parts, {g: identity(parts[g]) for g in GROUPS if parts[g] is not None})
                direct["normalized_mse"] = direct["mse"] / fit_rms2
                entry["metrics"][split]["direct"] = direct
        results.append(entry)
        node = export.setdefault(pair, {}).setdefault(component, {}).setdefault(candidate, {})
        node["shared"] = padded(chosen["shared"], component, candidate, src)
        node["cond"] = padded(chosen["cond"], component, candidate, src)
        node["rest"] = padded(chosen["rest"], component, candidate, src)
        print(pair, component, candidate, "alpha", entry["alpha"],
              "dev R2 shared %.4f split %.4f" % (entry["metrics"]["development"]["shared"]["r2"], entry["metrics"]["development"]["split"]["r2"]),
              flush=True)
    fp32 = {p: {c: {k: {g: {n: t.float() for n, t in v.items()} for g, v in groups.items()} for k, groups in cands.items()}
                for c, cands in comps.items()} for p, comps in export.items()}
    contract = dict(spatial="out = conv2d(x, W[:576] as [3,3,Cin,Cout] -> [Cout,Cin,3,3], b, padding=1) + mean_hw(x) @ W[576:640]",
                    pointer="out = cat(p, mean_hw(x)) @ W + b", groups="shared | cond | rest (by is_conditioning)",
                    source_dtype="spatial bf16 -> float32, pointer float32", pairs={p: v[:2] for p, v in PAIRS.items()})
    save(run / "mappers_fp64.pt", dict(maps=export, contract=contract))
    save(run / "mappers_fp32.pt", dict(maps=fp32, contract=contract))
    summary = dict(created=datetime.now().astimezone().isoformat(timespec="seconds"), alphas=ALPHAS, splits={
        s: dict(cases=stats[s]["cases"], videos=stats[s]["videos"], records=stats[s]["records"], datasets=stats[s]["datasets"],
                no_object_records=stats[s].get("no_object_records"),
                input_digest=stats[s]["input_digest"], seconds=stats[s]["seconds"]) for s in order},
        solve_seconds=time.monotonic() - started, results=results)
    write_json(run / "results.json", summary)
    print("solved", len(results), "maps in", f"{summary['solve_seconds']:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("accumulate")
    a.add_argument("--catalog", default="/workspace/states/indexes/catalog.json")
    a.add_argument("--root", default="/workspace/states")
    a.add_argument("--run", required=True)
    a.add_argument("--splits", default=",".join(SPLITS))
    a.add_argument("--device", default="cuda")
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--checkpoint", type=int, default=500)
    a.add_argument("--limit", type=int)
    a.add_argument("--checkpoints", default="/workspace/j700qtcgrg/CMMT/checkpoints")
    s = sub.add_parser("solve")
    s.add_argument("--run", required=True)
    args = parser.parse_args()
    accumulate(args) if args.command == "accumulate" else solve_all(args)


if __name__ == "__main__":
    main()
