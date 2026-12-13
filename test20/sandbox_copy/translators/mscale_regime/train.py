"""Training script for translators.mscale_regime.

Features:
- Computes train-split standardization buffers & initial pointer regime biases strictly from --train-split.
- Separate optimizer parameter groups (spatial UNet vs pointer main vs pointer aux residuals vs gate/biases).
- bfloat16 AMP for spatial UNet, float32 for loss and pointer branch.
- Evaluates on --dev-split (default dev_select!) every epoch, saving best.pt in exact sandbox.evaluate format.
- Optional paired per-record error dump for dev_select video-clustered paired bootstrap comparisons.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from sandbox import data, interface
from sandbox.evaluate import evaluate
from sandbox.metric import loss_for_training
from translators.mscale_regime import (
    build_record_meta,
    extract_pointer_cross_context,
    extract_spatial_summary,
)


@torch.no_grad()
def fit_train_pointer_stats(model, direction, train_split: str, device, max_cases: int = 500, workers: int = 4):
    """Estimate standardization stats and initial regime biases strictly on train_split."""
    ds = data.PairDataset(direction, train_split)
    n_use = min(len(ds), max_cases)
    if n_use < len(ds):
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(len(ds), generator=g)[:n_use].tolist()
        ds = torch.utils.data.Subset(ds, idx)
    dl = torch.utils.data.DataLoader(
        ds, batch_size=8, shuffle=False, num_workers=workers, collate_fn=data.pad_collate, pin_memory=True
    )

    pt_sum = torch.zeros(261, dtype=torch.float64, device=device)
    pt_sq = torch.zeros(261, dtype=torch.float64, device=device)
    sp_sum = torch.zeros(256, dtype=torch.float64, device=device)
    sp_sq = torch.zeros(256, dtype=torch.float64, device=device)
    cr_sum = torch.zeros(515, dtype=torch.float64, device=device)
    cr_sq = torch.zeros(515, dtype=torch.float64, device=device)
    n_all = 0

    bc_sum = torch.zeros(256, dtype=torch.float64, device=device); n_c = 0
    bp_sum = torch.zeros(256, dtype=torch.float64, device=device); n_p = 0
    ba_sum = torch.zeros(256, dtype=torch.float64, device=device); n_a = 0

    for batch in dl:
        b = data.to_device(batch, device)
        v = b['valid']
        meta = build_record_meta(b)
        pt_in = torch.cat([b['source_pointer'].float(), meta], dim=-1)[v].double()
        sp_in = extract_spatial_summary(b['source_spatial'], v)[v].double()
        cr_in = extract_pointer_cross_context(b)[v].double()

        pt_sum += pt_in.sum(0); pt_sq += pt_in.square().sum(0)
        sp_sum += sp_in.sum(0); sp_sq += sp_in.square().sum(0)
        cr_sum += cr_in.sum(0); cr_sq += cr_in.square().sum(0)
        n_all += pt_in.shape[0]

        tgt_pt = b['target_pointer'].float()
        ic = v & b['is_conditioning']
        t_pres = v & (~ic) & (b['target_presence_logit'] > 0.0)
        t_abs = v & (~ic) & (b['target_presence_logit'] <= 0.0)
        if ic.any():
            bc_sum += tgt_pt[ic].double().sum(0); n_c += int(ic.sum())
        if t_pres.any():
            bp_sum += tgt_pt[t_pres].double().sum(0); n_p += int(t_pres.sum())
        if t_abs.any():
            ba_sum += tgt_pt[t_abs].double().sum(0); n_a += int(t_abs.sum())

    pt_mu = (pt_sum / n_all).float()
    pt_sd = (pt_sq / n_all - pt_mu.double().square()).clamp_min(1e-8).sqrt().float()
    sp_mu = (sp_sum / n_all).float()
    sp_sd = (sp_sq / n_all - sp_mu.double().square()).clamp_min(1e-8).sqrt().float()
    cr_mu = (cr_sum / n_all).float()
    cr_sd = (cr_sq / n_all - cr_mu.double().square()).clamp_min(1e-8).sqrt().float()

    b_cond = (bc_sum / max(n_c, 1)).float() if n_c > 0 else None
    b_pres = (bp_sum / max(n_p, 1)).float() if n_p > 0 else None
    no_obj = (ba_sum / max(n_a, 1)).float() if n_a > 0 else None
    model.pointer_net.set_stats(pt_mu, pt_sd, sp_mu, sp_sd, cr_mu, cr_sd, b_cond=b_cond, b_pres=b_pres, no_obj_ptr=no_obj)


def build_param_groups(model, lr_spatial: float, wd_spatial: float,
                       lr_pointer: float, wd_pointer_main: float, wd_pointer_resid: float):
    sp_decay, sp_nodecay = [], []
    pt_main, pt_resid, pt_nodecay = [], [], []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith('spatial_net.'):
            if p.ndim <= 1 or name.endswith('.bias'):
                sp_nodecay.append(p)
            else:
                sp_decay.append(p)
        else:
            if p.ndim <= 1 or name.endswith('.bias') or 'gate.' in name:
                pt_nodecay.append(p)
            elif any(k in name for k in ('sp_pres.', 'sp_cond.', 'cr_pres.', 'cr_cond.')):
                pt_resid.append(p)
            else:
                pt_main.append(p)

    groups = []
    if sp_decay:
        groups.append({'params': sp_decay, 'lr': lr_spatial, 'weight_decay': wd_spatial})
    if sp_nodecay:
        groups.append({'params': sp_nodecay, 'lr': lr_spatial, 'weight_decay': 0.0})
    if pt_main:
        groups.append({'params': pt_main, 'lr': lr_pointer, 'weight_decay': wd_pointer_main})
    if pt_resid:
        groups.append({'params': pt_resid, 'lr': lr_pointer, 'weight_decay': wd_pointer_resid})
    if pt_nodecay:
        groups.append({'params': pt_nodecay, 'lr': lr_pointer, 'weight_decay': 0.0})
    return groups


@torch.no_grad()
def evaluate_with_video_errors(model, direction, split: str, batch_size: int, workers: int, device: str):
    """Run exact sandbox.evaluate AND collect per-video error sums for paired bootstrap."""
    report = evaluate(model, direction, split=split, batch_size=batch_size, workers=workers, device=device)
    # Collect per-video sums in one quick pass (or only when requested)
    manifest_map = {c['key']: f"{c['dataset']}::{c['video_id']}" for c in data.cases(split)}
    scale = data.scales()[direction[1]]
    vs = defaultdict(lambda: [0.0, 0.0, 0])
    model.eval()
    for batch in data.loader(direction, split, batch_size=batch_size, shuffle=False, workers=workers):
        b = data.to_device(batch, device)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            sp, pt = model(interface.strip_targets(b))
        v = b['valid']
        se = (sp.float() - b['target_spatial'].float()).square().flatten(2).mean(2).cpu().numpy()
        pe = (pt.float() - b['target_pointer'].float()).square().mean(2).cpu().numpy()
        v_cpu = batch['valid'].numpy()
        for i, key in enumerate(batch['key']):
            vk = manifest_map[key]
            m = v_cpu[i]
            vs[vk][0] += float(se[i, m].sum())
            vs[vk][1] += float(pe[i, m].sum())
            vs[vk][2] += int(m.sum())
    return report, dict(vs), scale


def main():
    torch.multiprocessing.set_sharing_strategy('file_system')
    ap = argparse.ArgumentParser()
    ap.add_argument('--direction', required=True)
    ap.add_argument('--factory', default='translators.mscale_regime')
    ap.add_argument('--out', required=True)
    ap.add_argument('--train-split', default='train')
    ap.add_argument('--dev-split', default='dev_select')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--lr-spatial', type=float, default=1.5e-3)
    ap.add_argument('--wd-spatial', type=float, default=1e-2)
    ap.add_argument('--lr-pointer', type=float, default=3e-3)
    ap.add_argument('--wd-pointer-main', type=float, default=1e-2)
    ap.add_argument('--wd-pointer-resid', type=float, default=1e-1)
    ap.add_argument('--warmup-ratio', type=float, default=0.05)
    ap.add_argument('--clip', type=float, default=1.0)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--save-video-errors', action='store_true')
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    direction = data.parse_direction(a.direction)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)

    model = interface.build(a.factory, direction).to(device)
    t_stat = time.time()
    fit_train_pointer_stats(model, direction, a.train_split, device, max_cases=500, workers=min(a.workers, 4))
    print(f'Fitted train pointer stats in {time.time()-t_stat:.1f}s | params={sum(p.numel() for p in model.parameters()):,}', flush=True)

    scale = data.scales()[direction[1]]
    groups = build_param_groups(model, a.lr_spatial, a.wd_spatial, a.lr_pointer, a.wd_pointer_main, a.wd_pointer_resid)
    opt = torch.optim.AdamW(groups)

    train_loader = data.loader(direction, a.train_split, a.batch_size, shuffle=True, workers=a.workers, seed=a.seed)
    total_steps = a.epochs * len(train_loader)
    warmup_steps = max(100, int(total_steps * a.warmup_ratio))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup_steps) * 0.5 * (1.0 + math.cos(math.pi * min(s / max(total_steps, 1), 1.0)))
    )

    # Small fixed subset of train_split for true eval()-mode train loss tracking (first 250 cases)
    tr_full_ds = data.PairDataset(direction, a.train_split)
    tr_sub_ds = torch.utils.data.Subset(tr_full_ds, list(range(min(250, len(tr_full_ds)))))
    tr_eval_loader = torch.utils.data.DataLoader(
        tr_sub_ds, batch_size=a.batch_size, shuffle=False, num_workers=min(a.workers, 4),
        collate_fn=data.pad_collate, pin_memory=True
    )

    history, best = [], math.inf
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0 = time.time()
        run_s, run_p, run_n = 0.0, 0.0, 0
        for batch in train_loader:
            b = data.to_device(batch, device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                sp, pt = model(interface.strip_targets(b))
                interface.check_output(sp, pt, b)
                loss = loss_for_training(sp.float(), pt.float(), b, scale)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
            sched.step()
            with torch.no_grad():
                v = b['valid']
                n = int(v.sum())
                se = (sp.float()[v] - b['target_spatial'].float()[v]).square().flatten(1).mean(1).sum().item()
                pe = (pt.float()[v] - b['target_pointer'].float()[v]).square().mean(1).sum().item()
                run_s += se / (scale['spatial'] ** 2)
                run_p += pe / (scale['pointer'] ** 2)
                run_n += n

        # True eval()-mode train loss on fixed 250-case subset
        model.eval()
        ts, tp, tn = 0.0, 0.0, 0
        with torch.no_grad():
            for batch in tr_eval_loader:
                b = data.to_device(batch, device)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    sp, pt = model(interface.strip_targets(b))
                v = b['valid']
                ts += (sp.float()[v] - b['target_spatial'].float()[v]).square().flatten(1).mean(1).sum().item() / (scale['spatial'] ** 2)
                tp += (pt.float()[v] - b['target_pointer'].float()[v]).square().mean(1).sum().item() / (scale['pointer'] ** 2)
                tn += int(v.sum())
        tr_eval_sp, tr_eval_pt = ts / max(tn, 1), tp / max(tn, 1)

        dev = evaluate(model, direction, split=a.dev_split, batch_size=a.batch_size, workers=min(a.workers, 4), device=a.device)
        row = dict(
            epoch=epoch,
            train_running=dict(spatial=run_s / max(run_n, 1), pointer=run_p / max(run_n, 1),
                               state_loss=(run_s + run_p) / max(run_n, 1)),
            train_eval_250=dict(spatial=tr_eval_sp, pointer=tr_eval_pt, state_loss=tr_eval_sp + tr_eval_pt),
            dev=dev,
            seconds=time.time() - t0,
        )
        history.append(row)
        state = dict(model=model.state_dict(), epoch=epoch, args=vars(a))
        torch.save(state, out / 'last.pt')
        if dev['all']['state_loss'] < best:
            best = dev['all']['state_loss']
            torch.save(state, out / 'best.pt')
        (out / 'history.json').write_text(json.dumps(history, indent=1))
        print(
            f"ep {epoch:2d} | tr_ev {tr_eval_sp:.4f}+{tr_eval_pt:.4f}={tr_eval_sp+tr_eval_pt:.4f} | "
            f"{a.dev_split} {dev['all']['spatial']:.4f}+{dev['all']['pointer']:.4f}={dev['all']['state_loss']:.4f} "
            f"(cond pt={dev['conditioning']['pointer']:.4f}, abs pt={dev['source_absent']['pointer']:.4f}) "
            f"({row['seconds']:.0f}s)",
            flush=True,
        )

    if a.save_video_errors:
        model.load_state_dict(torch.load(out / 'best.pt', map_location='cpu', weights_only=True)['model'])
        model.to(device)
        rep, vs, sc = evaluate_with_video_errors(model, direction, a.dev_split, a.batch_size, min(a.workers, 4), a.device)
        (out / f'{a.dev_split}_best.json').write_text(json.dumps(rep, indent=1))
        (out / f'{a.dev_split}_video_errors.json').write_text(json.dumps({'scale': sc, 'video_errors': vs}, indent=1))


if __name__ == '__main__':
    main()
