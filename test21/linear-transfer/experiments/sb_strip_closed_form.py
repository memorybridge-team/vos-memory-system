#!/usr/bin/env python3
"""Closed-form SAM2.1 Small -> Base+ memory maps with the no-object terms stripped (the paper's RoPE-strip step).

SAM2.1 adds the constant vector no_obj_embed_spatial to the spatial memory of a frame whose object score is
not positive, and replaces the object pointer by the constant no_obj_ptr. Both are model constants, not
scene content, yet large_closed_form.py fitted them into the maps. This script

  measure     counts, on a hash-ordered fit sample, how often Small and Base+ flag a record (pointer ==
              no_obj_ptr) and whether flagged records really carry the embedding (difference of the record
              means of flagged and unflagged records against no_obj_embed_spatial). Writes the strip decision
              per model and record group with a rule fixed beforehand.
  accumulate  FP64 sufficient statistics of Small -> Base+ (spatial 3x3 + mean, pointer + mean) on the fit
              split in hash order, with the embedding subtracted from each model's flagged records and the
              pointer fitted only where both pointers are real. Snapshots after 200 / 1,000 / 5,000 cases
              give the calibration-size sweep. The development split is accumulated twice, stripped and
              plain; the plain one must equal the stored statistics of the 2026-11-08 run.
  solve       affine and conv3_mean (+ pointer, pointer_mean) with the development-selected alpha; exports
              mappers_strip_fp32.pt in the format of mappers_fp32.pt plus a `strip` block, and the sweep maps.
  gain        per-channel contrast gain of the stripped maps (variance_gain.py rule, fit data only).
  evaluate    state-level R^2 of the plain and stripped maps on the external splits, against the raw target
              and the embedding-free target, with the inference rule of strip_translate.py.

Run folder: $W/runs/sb-linear-20261113 (never an existing run folder).
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import large_closed_form as lcf  # noqa: E402
from large_closed_form import (ALPHAS, GROUPS, Cases, catalog_splits, merged, padded, rows_of, save,  # noqa: E402
                               shifted_design, stats_for, video_id, write_json)
from linear_transfer.regression import per_feature_sse, select_alpha, solve  # noqa: E402
import strip_translate as st  # noqa: E402

CHECKPOINTS = "/workspace/j700qtcgrg/CMMT/checkpoints"
PLAIN_MAPPERS = "/workspace/linear-transfer-large-20261108/vos/mappers_fp32.pt"
SNAPSHOTS = (200, 1000, 5000)
# Fixed before the data were seen: strip a model's embedding in a record group only when the flagged records
# differ from the unflagged ones by about one embedding (scale of the difference vector on the embedding in
# [0.75, 1.25], cosine >= 0.9) and both kinds are common enough.
RULE = dict(min_records=100, scale_min=0.75, scale_max=1.25, cosine_min=0.9)
CANDIDATES = dict(spatial=("affine", "conv3_mean"), pointer=("affine", "pointer_mean"))


def hash_order(rows):
    return sorted(rows, key=lambda r: hashlib.sha256(r["relative"].encode()).hexdigest())


def load_constants(checkpoints=CHECKPOINTS):
    out = {}
    for key, model in (("S", "small"), ("B", "base_plus")):
        sd = torch.load(Path(checkpoints) / f"sam2.1_hiera_{model}.pt", map_location="cpu", weights_only=True)["model"]
        out[key] = dict(embed=sd["no_obj_embed_spatial"][0].double(), ptr=sd["no_obj_ptr"][0].double())
    return out


def loader_for(rows, root, workers):
    return torch.utils.data.DataLoader(Cases(rows, root), batch_size=None, shuffle=False, num_workers=workers,
                                       prefetch_factor=4 if workers else None)


# ---------------------------------------------------------------- statistics

class PairSums:
    """FP64 raw sums per record group for Small -> Base+ only (the S->B part of large_closed_form.Sums)."""

    SHAPES = dict(S_sp_xx=(641, 641), S_sp_xy=(641, 64), yy_B_sp=(64, 64),
                  S_pt_xx=(321, 321), S_pt_xy=(321, 256), yy_B_pt=(256, 256))

    def __init__(self, device):
        self.device = device
        self.t = {g: {k: torch.zeros(s, dtype=torch.float64, device=device) for k, s in self.SHAPES.items()} for g in GROUPS}
        self.records = {g: 0 for g in GROUPS}
        self.pointer_records = {g: 0 for g in GROUPS}

    def spatial(self, group, xS, xB):
        """xS, xB: [k,64,H,W] float64. Design columns (dy, dx, channel) 0..575, mean 576..639, bias 640."""
        t = self.t[group]
        k, c, h, w = xS.shape
        hw, n = h * w, k * h * w
        a = shifted_design(xS)
        a_rec = a.view(k, hw, 9 * c).sum(1)
        mS = xS.mean((2, 3))
        xx = t["S_sp_xx"]
        for i in range(9):
            xx[i * c:(i + 1) * c, i * c:9 * c] += a[:, i * c:(i + 1) * c].T @ a[:, i * c:]
        xx[:9 * c, 9 * c:10 * c] += a_rec.T @ mS
        xx[:9 * c, 640] += a_rec.sum(0)
        xx[9 * c:10 * c, 9 * c:10 * c] += hw * (mS.T @ mS)
        xx[9 * c:10 * c, 640] += hw * mS.sum(0)
        xx[640, 640] += n
        y = rows_of(xB)
        y_rec = y.view(k, hw, c).sum(1)
        t["S_sp_xy"][:9 * c] += a.T @ y
        t["S_sp_xy"][9 * c:10 * c] += mS.T @ y_rec
        t["S_sp_xy"][640] += y_rec.sum(0)
        t["yy_B_sp"] += y.T @ y
        self.records[group] += k

    def pointer(self, group, pS, mS, pB):
        t = self.t[group]
        d = torch.cat((pS, mS, torch.ones(len(pS), 1, dtype=pS.dtype, device=pS.device)), 1)
        t["S_pt_xx"] += d.T @ d
        t["S_pt_xy"] += d.T @ pB
        t["yy_B_pt"] += pB.T @ pB
        self.pointer_records[group] += len(pS)

    def partial(self):
        return {g: {k: v.detach().cpu().clone() for k, v in self.t[g].items()} for g in GROUPS}

    def load(self, partial, records, pointer_records):
        for g in GROUPS:
            for k, v in partial[g].items():
                self.t[g][k].copy_(v.to(self.device))
        self.records, self.pointer_records = dict(records), dict(pointer_records)

    def payload(self):
        out = {}
        for g in GROUPS:
            out[g] = {k: v.detach().cpu().clone() for k, v in self.t[g].items()}
            u = out[g]["S_sp_xx"]
            out[g]["S_sp_xx"] = torch.triu(u) + torch.triu(u, 1).T
        return dict(sums=out, records=dict(self.records), pointer_records=dict(self.pointer_records))


def embedding_free(x, flag, cond, embed, strip_cond, strip_rest):
    """x minus the model's embedding on flagged records of the groups where the embedding was confirmed."""
    drop = flag & st.gate(cond, strip_cond, strip_rest)
    return x - drop[:, None, None, None].to(x) * embed.to(x)[None, :, None, None]


def add_case(item, sums, consts, decisions, device, table):
    """sums: variant -> PairSums ('plain' | 'strip'); table[group] counts (fS*2+fB) over records."""
    cond = item["cond"].to(device)
    xS, xB = item["xS"].to(device).double(), item["xB"].to(device).double()
    pS, pB = item["pS"].to(device).double(), item["pB"].to(device).double()
    fS, fB = st.no_object(pS, consts["S"]["ptr"]), st.no_object(pB, consts["B"]["ptr"])
    for group, mask in (("cond", cond), ("rest", ~cond)):
        if not mask.any():
            continue
        table[group] += torch.bincount(fS[mask].long() * 2 + fB[mask].long(), minlength=4).cpu()
        if "plain" in sums:
            sums["plain"].spatial(group, xS[mask], xB[mask])
            sums["plain"].pointer(group, pS[mask], xS[mask].mean((2, 3)), pB[mask])
        if "strip" in sums:
            one = group == "cond"
            xs = embedding_free(xS[mask], fS[mask], torch.full_like(fS[mask], one), consts["S"]["embed"].to(device),
                                decisions["S_cond"], decisions["S_rest"])
            xb = embedding_free(xB[mask], fB[mask], torch.full_like(fB[mask], one), consts["B"]["embed"].to(device),
                                decisions["B_cond"], decisions["B_rest"])
            sums["strip"].spatial(group, xs, xb)
            both = mask & ~fS & ~fB
            if both.any():
                sums["strip"].pointer(group, pS[both], xS[both].mean((2, 3)), pB[both])


# ---------------------------------------------------------------- measure

class FlagStats:
    """Agreement of the two models' no-object flags, and the evidence that flagged records carry the embedding."""

    def __init__(self, device, consts):
        self.device = device
        self.consts = {m: {k: v.to(device) for k, v in c.items()} for m, c in consts.items()}
        self.table = {g: torch.zeros(4, dtype=torch.int64) for g in GROUPS}
        self.mean = {}

    def add(self, item):
        cond = item["cond"].to(self.device)
        flag, mean = {}, {}
        for m in "SB":
            flag[m] = st.no_object(item["p" + m].to(self.device), self.consts[m]["ptr"])
            mean[m] = item["x" + m].to(self.device).double().mean((2, 3))
        for g, mask in (("cond", cond), ("rest", ~cond)):
            if not mask.any():
                continue
            self.table[g] += torch.bincount(flag["S"][mask].long() * 2 + flag["B"][mask].long(), minlength=4).cpu()
            for m in "SB":
                e = self.consts[m]["embed"]
                for f in (False, True):
                    sel = mask & (flag[m] == f)
                    if not sel.any():
                        continue
                    mm = mean[m][sel]
                    t = (mm @ e) / e.dot(e)
                    rec = self.mean.setdefault((m, g, f), [0, torch.zeros_like(e), 0., 0.])
                    rec[0] += int(sel.sum())
                    rec[1] += mm.sum(0)
                    rec[2] += float(t.sum())
                    rec[3] += float(t.square().sum())

    def report(self):
        out = dict(agreement={}, embedding={})
        for g in GROUPS:
            c = self.table[g].tolist()
            out["agreement"][g] = dict(neither=c[0], base_only=c[1], small_only=c[2], both=c[3], records=sum(c))
        for m in "SB":
            e = self.consts[m]["embed"]
            out["embedding"][m] = {}
            for g in GROUPS:
                n1, s1, t1, q1 = self.mean.get((m, g, True), [0, None, 0., 0.])
                n0, s0, t0, q0 = self.mean.get((m, g, False), [0, None, 0., 0.])
                row = dict(flagged=n1, unflagged=n0)
                if n1 and n0:
                    delta = s1 / n1 - s0 / n0
                    row.update(scale=float(delta @ e / e.dot(e)), cosine=float(delta @ e / (delta.norm() * e.norm())),
                               projection_flagged=[t1 / n1, max(q1 / n1 - (t1 / n1) ** 2, 0.) ** .5],
                               projection_unflagged=[t0 / n0, max(q0 / n0 - (t0 / n0) ** 2, 0.) ** .5],
                               delta_norm=float(delta.norm()), embedding_norm=float(e.norm()))
                out["embedding"][m][g] = row
        return out


def decide(report):
    decisions = {}
    for m in "SB":
        for g in GROUPS:
            row = report["embedding"][m][g]
            ok = (row["flagged"] >= RULE["min_records"] and row["unflagged"] >= RULE["min_records"] and "scale" in row
                  and RULE["scale_min"] <= row["scale"] <= RULE["scale_max"] and row["cosine"] >= RULE["cosine_min"])
            decisions[f"{m}_{g}"] = bool(ok)
    return decisions


def cmd_measure(args):
    run, device = Path(args.run), torch.device(args.device)
    splits = catalog_splits(args.catalog)
    rows = hash_order(splits["fit"])[:args.cases]
    consts = load_constants(args.checkpoints)
    stats = FlagStats(device, consts)
    for item in loader_for(rows, args.root, args.workers):
        stats.add(item)
    report = stats.report()
    result = dict(created=datetime.now().astimezone().isoformat(timespec="seconds"), rule=RULE, split="fit (hash order)",
                  cases=len(rows), videos=len({(r["dataset"], video_id(r)) for r in rows}), **report, decisions=decide(report))
    write_json(run / "measure.json", result)
    print(json.dumps(result, indent=1))


# ---------------------------------------------------------------- accumulate

def run_split(args, name, rows, variants, snapshots, consts, decisions, device, run):
    stats_dir = run / "stats"
    finals = {v: stats_dir / f"{name}_{v}.pt" for v in variants}
    if all(f.exists() for f in finals.values()):
        print(name, "complete", flush=True)
        return
    check = stats_dir / f"{name}.checkpoint.pt"
    sums = {v: PairSums(device) for v in variants}
    table = {g: torch.zeros(4, dtype=torch.int64) for g in GROUPS}
    done, digests, elapsed, marks = 0, [], 0., {}
    if check.exists():
        saved = torch.load(check, map_location="cpu", weights_only=False)
        if saved["rows"] != [r["relative"] for r in rows[:saved["done"]]]:
            raise ValueError("checkpoint rows differ")
        for v in variants:
            sums[v].load(saved["partial"][v], saved["records"][v], saved["pointer_records"][v])
        table, done, digests, elapsed, marks = saved["table"], saved["done"], saved["digests"], saved["seconds"], saved["marks"]
    start = time.monotonic()
    for item in loader_for(rows[done:], args.root, args.workers):
        add_case(item, sums, consts, decisions, device, table)
        row = rows[done]
        digests.append([row["relative"], item["digests"]["S"], item["digests"]["B"]])
        done += 1
        if device.type == "cuda" and (done in snapshots or done % args.checkpoint == 0 or done == len(rows)):
            torch.cuda.synchronize()
        seconds = elapsed + time.monotonic() - start
        if done in snapshots and "strip" in sums and done not in marks:
            marks[done] = seconds
            payload = sums["strip"].payload()
            payload.update(split=name, variant="strip", cases=done, seconds=seconds,
                           videos=len({(r["dataset"], video_id(r)) for r in rows[:done]}))
            save(stats_dir / f"{name}_strip_n{done}.pt", payload)
            print(name, "snapshot", done, f"{seconds:.0f}s", flush=True)
        if done % args.checkpoint == 0 or done == len(rows):
            save(check, dict(partial={v: s.partial() for v, s in sums.items()}, records={v: s.records for v, s in sums.items()},
                             pointer_records={v: s.pointer_records for v, s in sums.items()}, table=table, done=done,
                             digests=digests, seconds=seconds, rows=[r["relative"] for r in rows[:done]], marks=marks))
            write_json(stats_dir / f"{name}.progress.json", dict(split=name, done=done, total=len(rows), seconds=seconds,
                                                                 unix_time=time.time()))
            print(name, done, "/", len(rows), f"{seconds:.0f}s", flush=True)
    if done != len(rows):
        raise RuntimeError("loader ended early")
    seconds = elapsed + time.monotonic() - start
    for v in variants:
        payload = sums[v].payload()
        payload.update(split=name, variant=v, cases=len(rows), videos=len({(r["dataset"], video_id(r)) for r in rows}),
                       flag_table={g: table[g].tolist() for g in GROUPS}, snapshot_seconds=marks, seconds=seconds,
                       input_digest=hashlib.sha256(json.dumps(digests).encode()).hexdigest())
        save(finals[v], payload)
    check.unlink(missing_ok=True)
    print(name, "complete", f"{seconds:.0f}s", flush=True)


def cmd_accumulate(args):
    run, device = Path(args.run), torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    splits = catalog_splits(args.catalog)
    measure = json.loads(Path(args.measure or run / "measure.json").read_text())
    decisions = measure["decisions"]
    consts = {m: {k: v.to(device) for k, v in c.items()} for m, c in load_constants(args.checkpoints).items()}
    plan = dict(catalog_sha256=hashlib.sha256(Path(args.catalog).read_bytes()).hexdigest(), decisions=decisions,
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), limit=args.limit,
                splits={k: len(v) for k, v in splits.items()}, torch=torch.__version__, device=str(device))
    plan_path = run / "plan.json"
    if plan_path.exists():
        old = json.loads(plan_path.read_text())
        if {k: old.get(k) for k in ("catalog_sha256", "decisions", "limit")} != {k: plan[k] for k in ("catalog_sha256", "decisions", "limit")}:
            raise ValueError("accumulation plan changed; use a new run folder")
    write_json(plan_path, plan)
    for name in args.splits.split(","):
        rows = hash_order(splits[name]) if name == "fit" else splits[name]
        if args.limit:
            rows = rows[:args.limit]
        variants = ("strip",) if name == "fit" else ("strip", "plain")
        run_split(args, name, rows, variants, SNAPSHOTS if name == "fit" else (), consts, decisions, device, run)


# ---------------------------------------------------------------- solve

def solve_component(fit, dev, component, candidates, groups=("shared", "cond", "rest")):
    """alpha chosen on development for every group; returns {candidate: {group: padded model}} and a log."""
    out, log = {}, {}
    for candidate in candidates:
        f = {g: stats_for(fit["sums"], "S2B", component, candidate, g) for g in GROUPS}
        d = {g: stats_for(dev["sums"], "S2B", component, candidate, g) for g in GROUPS}
        f["shared"], d["shared"] = merged([f["cond"], f["rest"]]), merged([d["cond"], d["rest"]])
        out[candidate], log[candidate] = {}, {}
        for group in groups:
            if f[group] is None or d[group] is None:
                raise ValueError(f"no statistics for {component} {candidate} {group}")
            rows = []
            for alpha in ALPHAS:
                model = solve(f[group], alpha)
                sse = per_feature_sse(d[group], model)
                rows.append(dict(alpha=alpha, development_mse=float(sse.sum()) / (d[group].n * len(d[group].my)),
                                 lambda_value=model.diagnostics["lambda_value"], rank=model.diagnostics["rank"], model=model))
            best = select_alpha(rows)
            out[candidate][group] = padded(best["model"], component, candidate, "S")
            log[candidate][group] = dict(alpha=best["alpha"], development_mse=best["development_mse"], observations=f[group].n,
                                         sweep=[{k: v for k, v in r.items() if k != "model"} for r in rows])
    return out, log


def strip_block(decisions, consts):
    return dict(e_S=consts["S"]["embed"].float(), e_B=consts["B"]["embed"].float(), nop_S=consts["S"]["ptr"].float(),
                nop_B=consts["B"]["ptr"].float(), S_cond=decisions["S_cond"], S_rest=decisions["S_rest"],
                B_cond=decisions["B_cond"], B_rest=decisions["B_rest"])


def export_maps(path, spatial, pointer, block, extra):
    to32 = lambda tree: {c: {g: {n: t.float() for n, t in v.items()} for g, v in groups.items()} for c, groups in tree.items()}
    contract = dict(spatial="out = conv2d(x - e_S*flag, W[:576] as [3,3,Cin,Cout] -> [Cout,Cin,3,3], b, padding=1) + mean_hw(x') @ W[576:640]; "
                            "flagged records get e_B added back",
                    pointer="out = cat(p, mean_hw(x')) @ W + b; flagged records get no_obj_ptr_B", groups="shared | cond | rest",
                    pairs=dict(S2B=["S", "B"]), strip_translate="strip_translate.translate")
    save(Path(path), dict(maps=dict(S2B=dict(spatial=to32(spatial), pointer=to32(pointer))), contract=contract, strip=block, **extra))


def cmd_solve(args):
    run = Path(args.run)
    consts = load_constants(args.checkpoints)
    decisions = json.loads(Path(args.measure or run / "measure.json").read_text())["decisions"]
    block = strip_block(decisions, consts)
    started = time.monotonic()
    load = lambda n: torch.load(run / "stats" / n, map_location="cpu", weights_only=False)
    fit, dev = load("fit_strip.pt"), load("development_strip.pt")
    spatial, slog = solve_component(fit, dev, "spatial", CANDIDATES["spatial"])
    pointer, plog = solve_component(fit, dev, "pointer", CANDIDATES["pointer"])
    seconds = time.monotonic() - started
    export_maps(run / "mappers_strip_fp32.pt", spatial, pointer, block, dict(decisions=decisions))
    sweep = {}
    for n in SNAPSHOTS:
        path = run / "stats" / f"fit_strip_n{n}.pt"
        if not path.exists():
            continue
        t0 = time.monotonic()
        snap = load(path.name)
        sp, sl = solve_component(snap, dev, "spatial", ("conv3_mean",), groups=("shared",))
        pt, pl = solve_component(snap, dev, "pointer", ("pointer_mean",), groups=("shared",))
        for tree in (sp, pt):  # evaluators address cond/rest too: reuse the shared map
            for cand in tree.values():
                cand["cond"], cand["rest"] = cand["shared"], cand["shared"]
        export_maps(run / f"mappers_strip_n{n}_fp32.pt", sp, pt, block, dict(decisions=decisions, calibration_cases=n))
        sweep[n] = dict(cases=snap["cases"], videos=snap["videos"], records=snap["records"], accumulate_seconds=snap["seconds"],
                        solve_seconds=time.monotonic() - t0, alpha_spatial=sl["conv3_mean"]["shared"]["alpha"],
                        alpha_pointer=pl["pointer_mean"]["shared"]["alpha"])
    write_json(run / "results_strip.json", dict(
        created=datetime.now().astimezone().isoformat(timespec="seconds"), decisions=decisions, alphas=ALPHAS,
        fit=dict(cases=fit["cases"], videos=fit["videos"], records=fit["records"], pointer_records=fit["pointer_records"],
                 flag_table=fit["flag_table"], seconds=fit["seconds"]),
        development=dict(cases=dev["cases"], records=dev["records"], pointer_records=dev["pointer_records"]),
        solve_seconds=seconds, spatial=slog, pointer=plog, sweep=sweep))
    for cand, groups in slog.items():
        print("spatial", cand, {g: (v["alpha"], round(v["development_mse"], 5)) for g, v in groups.items()})
    for cand, groups in plog.items():
        print("pointer", cand, {g: (v["alpha"], round(v["development_mse"], 5)) for g, v in groups.items()})
    print("sweep", json.dumps(sweep))


def cmd_check_plain(args):
    """Development statistics, plain variant, against the stored statistics of the 2026-11-08 run."""
    run = Path(args.run)
    mine = torch.load(run / "stats" / "development_plain.pt", map_location="cpu", weights_only=False)
    old = torch.load(Path(args.old_stats), map_location="cpu", weights_only=False)
    worst = 0.
    for g in GROUPS:
        for key, cols in (("S_sp_xx", None), ("S_sp_xy", slice(0, 64)), ("yy_B_sp", None), ("S_pt_xx", None), ("S_pt_xy", slice(0, 256)),
                          ("yy_B_pt", None)):
            a, b = mine["sums"][g][key], old["sums"][g][key]
            b = b if cols is None else b[:, cols]
            rel = float((a - b).abs().max() / b.abs().max())
            worst = max(worst, rel)
            print(g, key, "max relative difference %.2e" % rel)
    print("records", mine["records"], old["records"])
    if mine["records"] != old["records"] or worst > 1e-9:
        raise SystemExit("plain statistics differ from the stored run")
    print("plain statistics match the 2026-11-08 run")


# ---------------------------------------------------------------- gain

def cmd_gain(args):
    sys.path.insert(0, str(HERE))
    import variance_gain as vg  # noqa: E402
    run, device = Path(args.run), torch.device(args.device)
    torch.set_num_threads(args.threads)
    payload = torch.load(run / "mappers_strip_fp32.pt", map_location="cpu", weights_only=True)
    maps, cfg = payload["maps"]["S2B"], payload["strip"]
    cfg = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cfg.items()}
    splits = catalog_splits(args.catalog)
    specs = ["conv3_mean", "affine"]
    pointer = maps["pointer"]["pointer_mean"]["shared"]

    def run_rows(rows, gains=None):
        acc = {s: dict(y=torch.zeros(64, dtype=torch.float64, device=device), p=torch.zeros(64, dtype=torch.float64, device=device),
                       sse=0., sse_gain=0., n=0) for s in specs}
        for item in loader_for(rows, args.root, args.workers):
            x, p = item["xS"].to(device).float(), item["pS"].to(device).float()
            cond, y = item["cond"].to(device), item["xB"].to(device).double()
            for s in specs:
                a = acc[s]
                res = st.translate(x, p, cond, maps["spatial"][s]["shared"], pointer, cfg)
                yhat = res["content"].double()
                a["y"] += (y - y.mean((2, 3), keepdim=True)).square().sum((0, 2, 3))
                a["p"] += (yhat - yhat.mean((2, 3), keepdim=True)).square().sum((0, 2, 3))
                a["sse"] += float((res["raw"].double() - y).square().sum())
                if gains is not None:
                    raw = st.translate(x, p, cond, maps["spatial"][s]["shared"], pointer, cfg, gain=gains[s][None, :, None, None].float())["raw"]
                    a["sse_gain"] += float((raw.double() - y).square().sum())
                a["n"] += y.shape[0] * 4096
        return acc

    fit_rows = vg.sample(splits["fit"], args.fit_cases)
    acc = run_rows(fit_rows)
    gains, report = {}, dict(fit_cases=len(fit_rows), maps={})
    for s, a in acc.items():
        g = (a["y"] / a["p"]).sqrt()
        gains[s] = g
        report["maps"][f"S2B:{s}"] = dict(gain_per_channel=g.tolist(), gain_scalar=float((a["y"].sum() / a["p"].sum()).sqrt()),
                                          gain_min=float(g.min()), gain_median=float(g.median()), gain_max=float(g.max()),
                                          within_record_variance_ratio=float(a["p"].sum() / a["y"].sum()))
    for split in ("development", "m3vos", "pumavos"):
        rows = vg.sample(splits[split], args.eval_cases)
        for s, a in run_rows(rows, gains).items():
            report["maps"][f"S2B:{s}"][split] = dict(cases=len(rows), mse=a["sse"] / (a["n"] * 64), mse_gain=a["sse_gain"] / (a["n"] * 64),
                                                     within_record_variance_ratio=float(a["p"].sum() / a["y"].sum()))
    torch.save({f"S2B:{s}": g.cpu().float() for s, g in gains.items()}, run / "variance_gain_strip.pt")
    write_json(run / "variance_gain_strip.json", report)
    for k, r in report["maps"].items():
        print(k, "scalar gain %.4f median %.4f [%.4f, %.4f]" % (r["gain_scalar"], r["gain_median"], r["gain_min"], r["gain_max"]),
              {s: (round(r[s]["mse"], 5), round(r[s]["mse_gain"], 5)) for s in ("development", "m3vos", "pumavos")})


# ---------------------------------------------------------------- evaluate

def predictors(args, run):
    plain = args.plain_mappers
    specs = [dict(name="direct", mode="direct"),
             dict(name="plain_affine", mode="plain", maps=plain, spatial="affine", pointer="affine"),
             dict(name="plain_conv", mode="plain", maps=plain, spatial="conv3_mean", pointer="pointer_mean"),
             dict(name="strip_affine", mode="strip", maps=run / "mappers_strip_fp32.pt", spatial="affine", pointer="affine"),
             dict(name="strip_conv", mode="strip", maps=run / "mappers_strip_fp32.pt", spatial="conv3_mean", pointer="pointer_mean")]
    for n in SNAPSHOTS:
        if (run / f"mappers_strip_n{n}_fp32.pt").exists():
            specs.append(dict(name=f"strip_conv_n{n}", mode="strip", maps=run / f"mappers_strip_n{n}_fp32.pt",
                              spatial="conv3_mean", pointer="pointer_mean"))
    for s in specs:
        if s["mode"] != "direct":
            payload = torch.load(s["maps"], map_location="cpu", weights_only=True)
            s["sp"] = payload["maps"]["S2B"]["spatial"][s["spatial"]]["shared"]
            s["pt"] = payload["maps"]["S2B"]["pointer"][s["pointer"]]["shared"]
            s["cfg"] = payload.get("strip")
    return specs


def cmd_evaluate(args):
    run, device = Path(args.run), torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    splits = catalog_splits(args.catalog)
    consts = load_constants(args.checkpoints)
    specs = predictors(args, run)
    cfg = torch.load(run / "mappers_strip_fp32.pt", map_location="cpu", weights_only=True)["strip"]
    cfg = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cfg.items()}
    for s in specs:
        for key in ("sp", "pt"):
            if key in s:
                s[key] = {k: v.to(device) for k, v in s[key].items()}
        if s.get("cfg") is not None:
            s["cfg"] = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in s["cfg"].items()}
    results = {}
    for name in args.splits.split(","):
        rows = splits[name][:args.limit] if args.limit else splits[name]
        flags = FlagStats(device, consts)
        z = lambda d: torch.zeros(d, dtype=torch.float64, device=device)
        sst = {g: dict(n=0, y1=z(64), y2=z(64), c1=z(64), c2=z(64), pn=0, p1=z(256), p2=z(256)) for g in GROUPS}
        sse = {s["name"]: {g: dict(raw=0., content=0., ptr=0.) for g in GROUPS} for s in specs}
        started = time.monotonic()
        for item in loader_for(rows, args.root, args.workers):
            flags.add(item)
            cond = item["cond"].to(device)
            x, p = item["xS"].to(device).float(), item["pS"].to(device).float()
            yraw, pB = item["xB"].to(device).double(), item["pB"].to(device).double()
            fB = st.no_object(pB, cfg["nop_B"])
            ycon = yraw - (fB & st.gate(cond, cfg["B_cond"], cfg["B_rest"]))[:, None, None, None].double() * cfg["e_B"].double()[None, :, None, None]
            for g, mask in (("cond", cond), ("rest", ~cond)):
                if not mask.any():
                    continue
                a = sst[g]
                a["n"] += int(mask.sum()) * 4096
                a["y1"] += yraw[mask].sum((0, 2, 3))
                a["y2"] += yraw[mask].square().sum((0, 2, 3))
                a["c1"] += ycon[mask].sum((0, 2, 3))
                a["c2"] += ycon[mask].square().sum((0, 2, 3))
                a["pn"] += int(mask.sum())
                a["p1"] += pB[mask].sum(0)
                a["p2"] += pB[mask].square().sum(0)
            for s in specs:
                if s["mode"] == "direct":
                    raw = content = x
                    ptr = p
                elif s["mode"] == "plain":
                    raw = content = st.conv_map(s["sp"], x)
                    ptr = st.pointer_map(s["pt"], p, x)
                else:
                    res = st.translate(x, p, cond, s["sp"], s["pt"], s["cfg"])
                    raw, content, ptr = res["raw"], res["content"], res["ptr"]
                for g, mask in (("cond", cond), ("rest", ~cond)):
                    if mask.any():
                        e = sse[s["name"]][g]
                        e["raw"] += float((raw.double()[mask] - yraw[mask]).square().sum())
                        e["content"] += float((content.double()[mask] - ycon[mask]).square().sum())
                        e["ptr"] += float((ptr.double()[mask] - pB[mask]).square().sum())
        def total_ss(key_n, key1, key2, groups):
            """(sum of squares around the pooled mean of the groups, observation count) of one target kind."""
            n = sum(sst[g][key_n] for g in groups)
            if n == 0:
                return None
            y1 = sum(sst[g][key1] for g in groups)
            y2 = sum(sst[g][key2] for g in groups)
            return float((y2 - y1.square() / n).sum()), n
        out = dict(cases=len(rows), seconds=time.monotonic() - started, flags=flags.report(), predictors={})
        for s in specs:
            row = {}
            for label, groups in (("all", GROUPS), ("cond", ("cond",)), ("rest", ("rest",))):
                for kind, (n_key, k1, k2) in dict(raw=("n", "y1", "y2"), content=("n", "c1", "c2"), ptr=("pn", "p1", "p2")).items():
                    ref = total_ss(n_key, k1, k2, groups)
                    if ref is None:
                        continue
                    err = sum(sse[s["name"]][g][kind] for g in groups)
                    row[f"r2_{kind}_{label}"] = 1 - err / ref[0]
                    row[f"mse_{kind}_{label}"] = err / (ref[1] * (256 if kind == "ptr" else 64))
            out["predictors"][s["name"]] = row
        results[name] = out
        print(name, {k: round(v["r2_raw_all"], 4) for k, v in out["predictors"].items()}, flush=True)
    write_json(run / "state_eval.json", dict(created=datetime.now().astimezone().isoformat(timespec="seconds"), splits=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["measure", "accumulate", "solve", "check-plain", "gain", "evaluate"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--catalog", default="/workspace/states/indexes/catalog.json")
    parser.add_argument("--root", default="/workspace/states")
    parser.add_argument("--checkpoints", default=CHECKPOINTS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--measure")
    parser.add_argument("--cases", type=int, default=2000, help="measure: hash-ordered fit cases")
    parser.add_argument("--splits", default=None)
    parser.add_argument("--checkpoint", type=int, default=500)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--fit-cases", type=int, default=1000)
    parser.add_argument("--eval-cases", type=int, default=300)
    parser.add_argument("--plain-mappers", default=PLAIN_MAPPERS)
    parser.add_argument("--old-stats", default="/workspace/linear-transfer-large-20261108/runs/closed-form-slb-20261108/stats/development.pt")
    args = parser.parse_args()
    lcf.MODELS.pop("L", None)  # Cases then loads Small and Base+ only
    if args.splits is None:
        args.splits = "fit,development" if args.command == "accumulate" else "development,mose_validation,m3vos,pumavos,vost"
    {"measure": cmd_measure, "accumulate": cmd_accumulate, "solve": cmd_solve, "check-plain": cmd_check_plain,
     "gain": cmd_gain, "evaluate": cmd_evaluate}[args.command](args)


if __name__ == "__main__":
    main()
