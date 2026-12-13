#!/usr/bin/env python3
"""Conditioning record through the backbone feature instead of the memory (state level, closed form).

The live diagnostics put the Small -> Large loss in the conditioning (prompt-frame) spatial record, and a
memory-space map saturates near R^2 .75 there (cond_map_capacity.py). SAM2 builds that record as
MemoryEncoder(top-level backbone feature [256 x 64 x 64], prompt mask). This checks a different place to
put the linear map:

  trunk1 / trunk3 the same, from Small's trunk (stride 16 + upsampled stride 32, 1,152 channels; the
                  FPN neck is linear in these).
  feat1 / feat3   Small's top-level backbone feature on the prompt frame -> affine (1x1 or 3x3) -> Large's
                  feature space -> Large's own memory encoder with the GT prompt mask (SAM2's code path).
  maskonly        the same path with a constant feature (fit mean): what the mask alone explains.
  conv            the J&F conv map (conv3_mean, vos/mappers_fp32.pt) on Small's catalog record (baseline).
  true            the same path with Large's real feature (validation: must reproduce the catalog record).

Fit: one frame per video from the fit split (MOSEv2/LVOSv2 train), every 10th video held out for alpha.
Test: distinct prompts of PUMaVOS and M3-VOS (scene-clean). R^2 is pooled over each split, around the
split's own per-channel mean, against the catalog Large conditioning record.

  python feat_path_check.py OUT N_FIT N_M3 [large|base]   (target model; default large)
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import jf_eval
import unseen_eval as live

CAT = Path('/workspace/states')
MAPPERS = '/workspace/linear-transfer-large-20261108/vos/mappers_fp32.pt'
dev = torch.device('cuda')
ALPHAS = [0.0, 1e-8, 1e-6, 1e-4, 1e-2]
TARGETS = {'large': ('configs/sam2.1/sam2.1_hiera_l.yaml', 'sam2.1_hiera_large.pt', 'large', 'S2L'),
           'base': ('configs/sam2.1/sam2.1_hiera_b+.yaml', 'sam2.1_hiera_base_plus.pt', 'base_plus', 'S2B')}
MEAN = torch.tensor([.485, .456, .406])[:, None, None]
STD = torch.tensor([.229, .224, .225])[:, None, None]
digest = lambda s: hashlib.sha256(s.encode()).hexdigest()


def prep(path):
    """Same resize/normalization as unseen_eval.Frames (the live evaluator)."""
    with Image.open(path) as image:
        x = torch.from_numpy(np.asarray(image.convert('RGB').resize((1024, 1024)), dtype=np.float32).copy() / 255)
    return (x.permute(2, 0, 1) - MEAN) / STD


def backbone(pred, x):
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        return pred.forward_image(x[None].to(dev))


class NoFrames:
    """Frame container for jf_eval.fresh: every feature comes from the cache, RGB is never read."""

    def __init__(self, n, h, w):
        self.n, self.height, self.width = n, h, w

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        raise RuntimeError('frame read')


def cond_memory(pred, x, bo, top, mask, p, n):
    """SAM2's own add_new_mask + preflight on frame p, with the top-level feature optionally replaced."""
    bo = dict(bo)
    bo['backbone_fpn'] = list(bo['backbone_fpn'])
    if top is not None:
        top = top.to(bo['backbone_fpn'][-1].dtype)
        bo['backbone_fpn'][-1] = top
        bo['vision_features'] = top
    state = jf_eval.fresh(pred, NoFrames(n, mask.shape[0], mask.shape[1]))
    state['cached_features'] = {p: (x[None].to(dev).float(), bo)}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        pred.add_new_mask(state, frame_idx=p, obj_id=1, mask=torch.as_tensor(mask, dtype=torch.bool))
        pred.propagate_in_video_preflight(state)
    torch.cuda.synchronize()  # SAM2 offloads the record with a non-blocking copy
    return state['output_dict_per_obj'][0]['cond_frame_outputs'][p]['maskmem_features'][0].float().to(dev)


KINDS = {'feat1': 257, 'feat3': 2305, 'trunk1': 1153, 'trunk3': 4225}


def rows(kind, fs, ft):
    """Per-position inputs [4096, d]. fs: Small neck top level [256,64,64]; ft: Small trunk stride 16 (384)
    + nearest-upsampled stride 32 (768) [1152,64,64]. 3x3 columns in unfold order (c, ky, kx)."""
    if kind == 'feat1':
        return fs.reshape(256, -1).T
    if kind == 'feat3':
        return F.unfold(fs[None], 3, padding=1)[0].T
    if kind == 'trunk1':
        return ft.reshape(1152, -1).T
    return torch.cat([F.unfold(ft[None, :384], 3, padding=1)[0].T, ft[384:].reshape(768, -1).T], 1)


def design(kind, fs, ft):
    z = rows(kind, fs, ft)
    return torch.cat([z, torch.ones(len(z), 1, device=dev)], 1).double()


def apply_map(kind, fs, ft, w, b):
    return (rows(kind, fs, ft).double() @ w + b).float().T.reshape(1, 256, 64, 64)


def small_inputs(small, x):
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        bo = small.forward_image(x[None].to(dev))
        trunk = small.image_encoder.trunk(x[None].to(dev))
    s3, s4 = trunk[2].float(), trunk[3].float()
    if s3.shape[-2:] != (64, 64) or s4.shape[-2:] != (32, 32) or s3.shape[1] + s4.shape[1] != 1152:
        raise ValueError(f'trunk shapes {s3.shape} {s4.shape}')
    ft = torch.cat([s3, F.interpolate(s4, scale_factor=2, mode='nearest')], 1)[0]
    return bo, bo['backbone_fpn'][-1][0].float(), ft


def conv_map(x):
    """vos/mappers_fp32.pt S2L conv3_mean (the map used for J&F), as large_vos_eval.linear."""
    sp = MAPS[PAIR]['spatial']['conv3_mean']['shared']
    w = sp['weight'].to(dev)
    kernel = w[:576].reshape(3, 3, 64, 64).permute(3, 2, 0, 1).contiguous()
    x = x[None]
    return (F.conv2d(x, kernel, sp['bias'].to(dev), padding=1) + (x.mean((2, 3)) @ w[576:640])[:, :, None, None])[0]


def cond_record(path):
    c = torch.load(CAT / path, map_location='cpu', weights_only=False)['canonical_state']
    i = c.is_conditioning[0, 0].nonzero().flatten().tolist()
    if len(i) != 1:
        raise ValueError(f'{len(i)} conditioning records')
    return c.spatial_memory[0, 0, i[0]].float().to(dev), int(c.frame_indices[0, 0, i[0]])


def main():
    global MAPS, PAIR
    OUT, N_FIT, N_M3 = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    target = sys.argv[4] if len(sys.argv) > 4 else 'large'
    config, checkpoint, record_key, pair = TARGETS[target]
    OUT.mkdir(parents=True, exist_ok=True)
    # Offline check only; importers (feat_vos_eval) keep the evaluator's defaults. The maps run in FP64.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    PAIR = pair
    t0 = time.time()
    MAPS = torch.load(MAPPERS, map_location='cpu', weights_only=True)['maps']
    from sam2.build_sam import build_sam2_video_predictor
    small = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_s.yaml', str(live.CHECKPOINTS / 'sam2.1_hiera_small.pt'), device='cuda')
    large = build_sam2_video_predictor(config, str(live.CHECKPOINTS / checkpoint), device='cuda')  # the target model
    catalog = json.loads((CAT / 'indexes/catalog.json').read_text())

    # ---- fit: one frame per fit video, hash order; every 10th video is the alpha (dev) set
    fit, seen = [], set()
    for r in sorted((r for r in catalog if r['dataset'] in ('MOSEv2', 'LVOSv2') and (r.get('case') or {}).get('paired_split') == 'fit'),
                    key=lambda r: digest(r['relative'])):
        key = (r['dataset'], r['alignment']['video_id'])
        if key not in seen:
            seen.add(key)
            fit.append(key)
        if len(fit) >= N_FIT:
            break
    dims = KINDS
    acc = {(k, part): dict(G=torch.zeros(d, d, device=dev, dtype=torch.float64), C=torch.zeros(d, 256, device=dev, dtype=torch.float64),
                           yy=torch.zeros((), device=dev, dtype=torch.float64))
           for k, d in dims.items() for part in ('fit', 'dev')}
    for i, (dataset, video) in enumerate(fit):
        paths, _ = jf_eval.video_paths(dataset, video)
        path = paths[int(digest(video)[:8], 16) % len(paths)]
        x = prep(path)
        _, fs, ft = small_inputs(small, x)
        fl = backbone(large, x)['backbone_fpn'][-1][0].float()
        y = fl.reshape(256, -1).T.double()
        part = 'dev' if i % 10 == 9 else 'fit'
        for k in dims:
            z = design(k, fs, ft)
            a = acc[k, part]
            a['G'] += z.T @ z
            a['C'] += z.T @ y
            a['yy'] += y.square().sum()
        if i % 100 == 0:
            print(f'fit {i}/{len(fit)} {time.time() - t0:.0f}s', flush=True)

    def centered(a):
        G, C = a['G'], a['C']
        n = G[-1, -1]
        mx, my = G[:-1, -1] / n, C[-1] / n
        return n, mx, my, G[:-1, :-1] - n * torch.outer(mx, mx), C[:-1] - n * torch.outer(mx, my)

    maps, report = {}, dict(n_fit=len(fit), alphas={})
    for k in dims:
        n, mx, my, Sxx, Sxy = centered(acc[k, 'fit'])
        d = acc[k, 'dev']
        nd = d['G'][-1, -1]
        sst = d['yy'] - (d['C'][-1].square().sum() / nd)
        best = None
        for alpha in ALPHAS:
            lam = alpha * Sxx.diagonal().mean()
            w = torch.linalg.solve(Sxx + lam * torch.eye(len(Sxx), device=dev, dtype=torch.float64), Sxy)
            b = my - mx @ w
            wb = torch.cat([w, b[None]], 0)
            sse = (wb * (d['G'] @ wb)).sum() - 2 * (wb * d['C']).sum() + d['yy']
            r2 = float(1 - sse / sst)
            report['alphas'][f'{k} {alpha:g}'] = r2
            print(f'{k} alpha {alpha:g} dev feature R2 {r2:.4f}', flush=True)
            if best is None or r2 > best[0] + 1e-8:
                best = (r2, alpha, w, b)
        maps[k] = best[2:]
        report[f'{k}_alpha'] = best[1]
        report[f'{k}_dev_feature_r2'] = best[0]
        feature_mean = my
    torch.save({k: dict(weight=w.float().cpu(), bias=b.float().cpu()) for k, (w, b) in maps.items()}, OUT / 'feature_maps.pt')
    const = feature_mean.float().reshape(1, 256, 1, 1).expand(1, 256, 64, 64).contiguous()

    # ---- test: distinct prompts, catalog Large conditioning record as target
    pairs = {}
    for r in sorted((r for r in catalog if r['dataset'] in ('PUMaVOS', 'M3VOS')), key=lambda r: digest(r['relative'])):
        a = r['large_alignment'] or r['alignment']
        key = (r['dataset'], a['video_id'], int(a['object_id']))
        if key not in pairs:
            pairs[key] = (r, a)
    m3 = [k for k in pairs if k[0] == 'M3VOS'][:N_M3]
    tests = [k for k in pairs if k[0] == 'PUMaVOS'] + m3
    methods = ('true', 'conv', *KINDS, 'maskonly')
    stats = {s: dict(n=0, y=torch.zeros(64, device=dev, dtype=torch.float64), yy=torch.zeros(64, device=dev, dtype=torch.float64),
                     **{m: 0.0 for m in methods}, **{'fsse_' + k: 0.0 for k in KINDS}, fy=torch.zeros(256, device=dev, dtype=torch.float64),
                     fyy=torch.zeros(256, device=dev, dtype=torch.float64), fn=0) for s in ('PUMaVOS', 'M3VOS')}
    cases, skipped = [], []
    for j, key in enumerate(tests):
        dataset, video_id, obj = key
        r, a = pairs[key]
        try:
            video = live.Video('pumavos' if dataset == 'PUMaVOS' else 'm3vos', video_id)
            yl, p = cond_record(r[record_key])
            xs_rec, ps = cond_record(r['small'])
            if p != a['prompt_runtime_index'] or ps != p:
                raise ValueError(f'prompt index {p}/{ps}/{a["prompt_runtime_index"]}')
            label, void = video.labels(p)
            mask = label == obj
            if not mask.any():
                raise ValueError('empty prompt mask')
            x = prep(video.frames[p])
            _, fs, ft = small_inputs(small, x)
            bl = backbone(large, x)
            fl = bl['backbone_fpn'][-1][0].float()
            n = len(video.frames)
            out = dict(true=cond_memory(large, x, bl, None, mask, p, n), conv=conv_map(xs_rec))
            fsse = {}
            for k in KINDS:
                fhat = apply_map(k, fs, ft, *maps[k])
                out[k] = cond_memory(large, x, bl, fhat, mask, p, n)
                fsse[k] = float((fhat[0] - fl).double().square().sum())
            out['maskonly'] = cond_memory(large, x, bl, const, mask, p, n)
        except Exception as error:  # report, never silently drop
            skipped.append(dict(key=list(key), error=f'{type(error).__name__}: {error}'[:300]))
            print('SKIP', key, skipped[-1]['error'], flush=True)
            continue
        s = stats[dataset]
        for k in KINDS:
            s['fsse_' + k] += fsse[k]
        yd = yl.double().reshape(64, -1)
        s['n'] += yd.shape[1]
        s['y'] += yd.sum(1)
        s['yy'] += yd.square().sum(1)
        fd = fl.double().reshape(256, -1)
        s['fn'] += fd.shape[1]
        s['fy'] += fd.sum(1)
        s['fyy'] += fd.square().sum(1)
        row = dict(dataset=dataset, video=video_id, object=obj, prompt=p)
        own_sst = float((yd - yd.mean(1, keepdim=True)).square().sum())
        for m in methods:
            e = float((out[m].double().reshape(64, -1) - yd).square().sum())
            s[m] += e
            row[m] = 1 - e / own_sst
        cases.append(row)
        if j % 25 == 0:
            print(f'test {j}/{len(tests)} {time.time() - t0:.0f}s', {m: round(row[m], 3) for m in methods}, flush=True)

    report['splits'] = {}
    for name, s in stats.items():
        if not s['n']:
            continue
        sst = float((s['yy'] - s['y'].square() / s['n']).sum())
        fsst = float((s['fyy'] - s['fy'].square() / s['fn']).sum())
        row = {m: 1 - s[m] / sst for m in methods}
        row.update({'feature_r2_' + k: 1 - s['fsse_' + k] / fsst for k in KINDS})
        row.update(prompts=sum(1 for c in cases if c['dataset'] == name))
        report['splits'][name] = row
        print(name, {k: round(v, 4) for k, v in row.items()}, flush=True)
    report['skipped'] = skipped
    report['seconds'] = time.time() - t0
    (OUT / 'report.json').write_text(json.dumps(report, indent=1))
    (OUT / 'cases.json').write_text(json.dumps(cases))
    print('done', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
