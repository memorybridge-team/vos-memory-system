"""Short state-level diagnostics of the translator design on real SAM 2.1 states.

Not a training run and not an accuracy evaluation: a few thousand updates on a
few hundred cases, state error and statistics only. Reads /workspace/states,
writes only into the folder given by --out.

Usage (on gpu-server, inside the folder that holds this file and ./src):
  CUDA_VISIBLE_DEVICES=0 python design_check.py --out results --updates 2000 --seeds 0 1
"""
import argparse, json, os, random, sys, time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from vos_memory_inspector.models import SAM21_MEMORY_SPEC as SPEC  # noqa: E402
from vos_memory_inspector.models._stitched import RIDGE_SCHEMA  # noqa: E402
from vos_memory_inspector.models.registry import build_translator  # noqa: E402

ROOT = "/workspace/states"
MODELS = ("small", "base_plus", "large")
PAIRS = (("small", "base_plus"), ("base_plus", "large"), ("small", "large"))
PRESETS = ("residual_mlp", "transformer", "residual_mlp_matched")


def pick_cases(dataset, fit_cases, held_cases, seed):
    names = None
    for model in MODELS:
        found = {f for f in os.listdir(f"{ROOT}/{model}/{dataset}") if f.endswith(".pt")}
        names = found if names is None else names & found
    names = sorted(names)
    random.Random(seed).shuffle(names)
    seen, picked = set(), []
    for name in names:  # one case per video, so held-out cases are other videos
        video = name.rsplit("_obj", 1)[0]
        if video in seen:
            continue
        seen.add(video)
        picked.append(name)
        if len(picked) == fit_cases + held_cases:
            break
    return picked[:fit_cases], picked[fit_cases:], len(names)


def load_set(model, dataset, cases):
    spatial, pointer, shapes = [], [], set()
    for case in cases:
        data = torch.load(f"{ROOT}/{model}/{dataset}/{case}", map_location="cpu", weights_only=False)
        state = data["canonical_state"]
        valid = state.validity[0, 0]
        shapes.add((tuple(state.spatial_memory.shape[3:]), str(state.spatial_memory.dtype),
                    tuple(state.object_pointer.shape[3:]), str(state.object_pointer.dtype)))
        spatial.append(state.spatial_memory[0, 0][valid])
        pointer.append(state.object_pointer[0, 0][valid])
    return torch.cat(spatial), torch.cat(pointer), sorted(shapes)


def ridge(x, y, alpha):
    """Row-vector convention y ~ x @ W + b; penalty alpha * trace(G) / D; float64."""
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = x - xm, y - ym
    gram = xc.T @ xc / len(x)
    penalty = alpha * gram.diagonal().mean() * torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    weight = torch.linalg.solve(gram + penalty, xc.T @ yc / len(x))
    return weight, ym - xm @ weight


def fit_ridge(fit_src, fit_tgt, dev, alpha_spatial=1e-6, alpha_pointer=1e-2):
    ss, sp = fit_src
    ts, tp = fit_tgt
    n = 0
    sx = torch.zeros(64, dtype=torch.float64, device=dev)
    sy = torch.zeros_like(sx)
    xx = torch.zeros(64, 64, dtype=torch.float64, device=dev)
    xy = torch.zeros_like(xx)
    for i in range(0, ss.shape[0], 32):
        x = ss[i:i + 32].to(dev).double().movedim(1, -1).reshape(-1, 64)
        y = ts[i:i + 32].to(dev).double().movedim(1, -1).reshape(-1, 64)
        n += x.shape[0]; sx += x.sum(0); sy += y.sum(0); xx += x.T @ x; xy += x.T @ y
    xm, ym = sx / n, sy / n
    gram = xx / n - torch.outer(xm, xm)
    cross = xy / n - torch.outer(xm, ym)
    weight = torch.linalg.solve(gram + alpha_spatial * gram.diagonal().mean() * torch.eye(64, dtype=torch.float64, device=dev), cross)
    bias = ym - xm @ weight
    pw, pb = ridge(sp.to(dev).double(), tp.to(dev).double(), alpha_pointer)
    return {"schema_version": RIDGE_SCHEMA, "source_spec": SPEC.to_dict(), "target_spec": SPEC.to_dict(),
            "spatial": {"weight": weight.float().cpu(), "bias": bias.float().cpu()},
            "pointer": {"weight": pw.float().cpu(), "bias": pb.float().cpu()},
            "provenance": {"artifact_sha256": "design-check", "data_identity": {"design_check": True}}}


@torch.no_grad()
def measure(model, held_src, held_tgt, dev, zero_branches=False):
    """State-level measures on held-out records."""
    ss, sp = held_src
    ts, tp = held_tgt
    model.eval()
    spatial = model.spatial
    sse = torch.zeros(64, dtype=torch.float64, device=dev)   # per channel
    t_sum = torch.zeros_like(sse); t_sq = torch.zeros_like(sse)
    o_sum = torch.zeros_like(sse); o_sq = torch.zeros_like(sse)
    z_sq = 0.0; attn_sq = 0.0; ffn_sq = 0.0; corr_sq = 0.0; res_sq = 0.0; corr_dot_res = 0.0
    count = 0
    for i in range(0, ss.shape[0], 16):
        x = ss[i:i + 16].to(dev).float()
        target = ts[i:i + 16].to(dev).float()
        tokens = spatial.stitch(x.flatten(2).transpose(1, 2))          # Z
        z = tokens
        if not zero_branches:
            for block in spatial.blocks:
                if block.attn is not None:
                    a = block.attn(block.norm_attn(tokens)); attn_sq += float(a.double().square().sum()); tokens = tokens + a
                f = block.mlp(block.norm_mlp(tokens)); ffn_sq += float(f.double().square().sum()); tokens = tokens + f
        out = tokens.transpose(1, 2).reshape(x.shape[0], 64, 64, 64)
        zt = z.transpose(1, 2).reshape(x.shape[0], 64, 64, 64)
        diff = (out - target).double()
        sse += diff.square().sum((0, 2, 3))
        td = target.double(); od = out.double()
        t_sum += td.sum((0, 2, 3)); t_sq += td.square().sum((0, 2, 3))
        o_sum += od.sum((0, 2, 3)); o_sq += od.square().sum((0, 2, 3))
        correction = (out - zt).double(); residual = (target - zt).double()
        z_sq += float(zt.double().square().sum()); corr_sq += float(correction.square().sum())
        res_sq += float(residual.square().sum()); corr_dot_res += float((correction * residual).sum())
        count += x.shape[0] * 64 * 64
    t_mean = t_sum / count; t_var = t_sq / count - t_mean ** 2
    o_mean = o_sum / count; o_var = o_sq / count - o_mean ** 2
    mse = sse / count
    pointer_out = model.pointer(sp.to(dev))
    ptarget = tp.to(dev)
    p_mse = (pointer_out - ptarget).double().square().mean(0)
    p_var = ptarget.double().var(0, unbiased=False)
    std_ratio = (o_var.clamp_min(0).sqrt() / t_var.sqrt())
    return {
        "spatial_mse": float(mse.mean()),
        "spatial_r2": float(1 - mse.sum() / t_var.sum()),                      # pooled over channels
        "spatial_r2_channel_min": float((1 - mse / t_var).min()),
        "pointer_mse": float(p_mse.mean()),
        "pointer_r2": float(1 - p_mse.sum() / p_var.sum()),
        "energy_ratio": float(o_sq.sum() / t_sq.sum()),                         # output mean square / target mean square
        "std_ratio_median": float(std_ratio.median()), "std_ratio_min": float(std_ratio.min()), "std_ratio_max": float(std_ratio.max()),
        "mean_gap_over_target_std": float(((o_mean - t_mean).abs() / t_var.sqrt()).mean()),
        "attn_over_stitched_rms": (attn_sq / z_sq) ** 0.5 if z_sq else 0.0,
        "ffn_over_stitched_rms": (ffn_sq / z_sq) ** 0.5 if z_sq else 0.0,
        "correction_over_stitched_rms": (corr_sq / z_sq) ** 0.5 if z_sq else 0.0,
        "correction_over_ridge_residual_rms": (corr_sq / res_sq) ** 0.5 if res_sq else 0.0,
        "cos_correction_vs_residual_of_stitch": corr_dot_res / ((corr_sq * res_sq) ** 0.5) if corr_sq and res_sq else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--dataset", default="MOSEv2/train")
    parser.add_argument("--fit-cases", type=int, default=160)
    parser.add_argument("--held-cases", type=int, default=40)
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--case-seed", type=int, default=7)
    parser.add_argument("--commit", default="unknown")
    parser.add_argument("--freeze-linear", action="store_true", help="keep the stitching layer and the pointer map at the ridge solution")
    parser.add_argument("--presets", nargs="+", default=list(PRESETS))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    dev = torch.device("cuda")
    log = open(out / "log.txt", "w")

    def say(*parts):
        line = " ".join(str(p) for p in parts)
        print(line, flush=True); log.write(line + "\n"); log.flush()

    say("command:", " ".join(sys.argv), "| commit:", args.commit, "| torch", torch.__version__, "|", torch.cuda.get_device_name(0))
    fit_names, held_names, common = pick_cases(args.dataset, args.fit_cases, args.held_cases, args.case_seed)
    say(f"dataset {args.dataset}: {common} cases common to the three sizes; fit {len(fit_names)} held-out {len(held_names)} (one case per video)")
    data, shapes = {}, {}
    started = time.time()
    for model in MODELS:
        fs, fp, s1 = load_set(model, args.dataset, fit_names)
        hs, hp, s2 = load_set(model, args.dataset, held_names)
        data[model] = ((fs, fp), (hs, hp)); shapes[model] = sorted(set(map(str, s1 + s2)))
        say(f"{model}: fit records {fs.shape[0]} held-out records {hs.shape[0]} shapes {shapes[model]} "
            f"spatial rms {float(fs.float().square().mean().sqrt()):.3f} pointer rms {float(fp.square().mean().sqrt()):.3f} ({time.time() - started:.0f}s)")
    results = {"args": vars(args), "shapes": shapes, "cases": {"fit": fit_names, "held_out": held_names}, "pairs": {}}

    for source, target in PAIRS:
        pair = f"{source}->{target}"
        fit_src, held_src = data[source]
        fit_tgt, held_tgt = data[target]
        spatial_scale = float(fit_tgt[0].float().square().mean())    # target mean square on the fit set, as the trainer uses
        pointer_scale = float(fit_tgt[1].square().mean())
        ridge_artifact = fit_ridge(fit_src, fit_tgt, dev)
        entry = {"spatial_scale": spatial_scale, "pointer_scale": pointer_scale, "runs": []}
        identity = build_translator("residual_mlp", SPEC, SPEC).to(dev)
        entry["identity"] = measure(identity, held_src, held_tgt, dev)
        identity.initialize_from_ridge(ridge_artifact)
        entry["ridge"] = measure(identity, held_src, held_tgt, dev)
        say(f"[{pair}] identity: R2 {entry['identity']['spatial_r2']:.3f} | ridge: spatial R2 {entry['ridge']['spatial_r2']:.4f} "
            f"mse/scale {entry['ridge']['spatial_mse'] / spatial_scale:.4f} pointer R2 {entry['ridge']['pointer_r2']:.4f} "
            f"energy {entry['ridge']['energy_ratio']:.3f} std-ratio median {entry['ridge']['std_ratio_median']:.3f}")
        ridge_weight = identity.spatial.stitch.linear.weight.detach().clone()
        for preset in args.presets:
            for seed in args.seeds:
                torch.manual_seed(seed)
                model = build_translator(preset, SPEC, SPEC).to(dev)
                model.initialize_from_ridge(ridge_artifact)
                if args.freeze_linear:
                    model.spatial.stitch.requires_grad_(False)
                    model.pointer.requires_grad_(False)
                optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
                generator = torch.Generator().manual_seed(seed)
                model.train()
                tic = time.time(); head = tail = 0.0
                for step in range(args.updates):
                    index = torch.randint(0, fit_src[0].shape[0], (args.batch,), generator=generator)
                    out_s = model.spatial(fit_src[0][index].to(dev).float())
                    out_p = model.pointer(fit_src[1][index].to(dev))
                    loss = (out_s - fit_tgt[0][index].to(dev).float()).square().mean() / spatial_scale
                    if not args.freeze_linear:
                        loss = loss + (out_p - fit_tgt[1][index].to(dev)).square().mean() / pointer_scale
                    if not torch.isfinite(loss):
                        raise RuntimeError("nonfinite loss")
                    optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
                    value = float(loss.detach())
                    if step < 100: head += value / 100
                    if step >= args.updates - 100: tail += value / 100
                seconds = time.time() - tic
                full = measure(model, held_src, held_tgt, dev)
                stitch_only = measure(model, held_src, held_tgt, dev, zero_branches=True)   # trained stitching layer, block removed
                drift = float((model.spatial.stitch.linear.weight.detach() - ridge_weight).norm() / ridge_weight.norm())
                run = {"preset": preset, "seed": seed, "updates": args.updates, "seconds": seconds,
                       "train_loss_first100": head, "train_loss_last100": tail, "after": full,
                       "after_stitch_only": stitch_only, "stitch_weight_drift": drift,
                       "parameters": model.parameter_breakdown()}
                entry["runs"].append(run)
                say(f"[{pair}] {preset:21s} seed {seed}: held-out spatial mse/scale ridge {entry['ridge']['spatial_mse'] / spatial_scale:.4f} -> {full['spatial_mse'] / spatial_scale:.4f} "
                    f"(stitch only {stitch_only['spatial_mse'] / spatial_scale:.4f}) R2 {full['spatial_r2']:.4f} | branch/Z: attn {full['attn_over_stitched_rms']:.3f} ffn {full['ffn_over_stitched_rms']:.3f} "
                    f"| corr/resid {full['correction_over_ridge_residual_rms']:.3f} cos {full['cos_correction_vs_residual_of_stitch']:.3f} | energy {full['energy_ratio']:.3f} "
                    f"std-ratio {full['std_ratio_median']:.3f} | stitch drift {drift:.3f} | train {head:.4f}->{tail:.4f} | {seconds:.0f}s")
        results["pairs"][pair] = entry
        (out / "results.json").write_text(json.dumps(results, indent=1))
    say("peak GPU MiB", torch.cuda.max_memory_allocated() // 2 ** 20, "| total seconds", round(time.time() - started))
    log.close()


if __name__ == "__main__":
    main()
