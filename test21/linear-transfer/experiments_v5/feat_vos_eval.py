#!/usr/bin/env python3
"""Live Small -> Large with the conditioning record rebuilt through the backbone feature.

Same evaluator and cases as large_vos_eval.py (unseen_eval + unseen_more, Large target). Adds one token:

  fcond:<kind>:<inner>   every record from <inner> (e.g. lin:S2L:conv3_mean:pointer_mean:shared), then the
                         conditioning record's spatial memory is replaced by Large's own memory encoder applied
                         to map_<kind>(Small's prompt-frame backbone feature) and the GT prompt mask.
                         kind: feat1, feat3, trunk1, trunk3 (feature_maps.pt from feat_path_check.py).

Large never sees the prompt-frame RGB. Its input is Small's feature of the prompt frame, which Small computed
when it was prompted (a deployment caches that one frame), mapped linearly. The image tensor and the other
Large backbone levels handed to SAM2 are zeros. Those levels only feed the conditioning pointer, which is
discarded (the pointer stays <inner>'s). The spatial memory depends only on the top-level feature and the
mask; feat_path_check validates that path against the catalog (R^2 1.0 with Large's real feature).

  LIN_RUN=... LIN_MAPPERS=.../vos/mappers_fp32.pt LIN_TARGET=large FEAT_MAPS=.../feature_maps.pt \\
      python feat_vos_eval.py --dataset pumavos --tag T --method fc=fcond:trunk3:lin:S2L:conv3_mean:pointer_mean:shared
"""
import os

import torch

import large_vos_eval  # noqa: F401  (Large target, lin:/paper/diagnostic tokens on Sources.resolve)
import feat_path_check as fpc
import jf_eval
import unseen_eval as live

FEAT_MAPS = os.environ['FEAT_MAPS']
CURRENT, CACHE = {}, {}


def template(large):
    """Backbone output with zero features and the (shape-only) positional encodings."""
    if 'template' not in CACHE:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            bo = large.forward_image(torch.zeros(1, 3, 1024, 1024, device=fpc.dev))
        bo = dict(bo)
        bo['backbone_fpn'] = [torch.zeros_like(f) for f in bo['backbone_fpn']]
        bo['vision_features'] = bo['backbone_fpn'][-1]
        CACHE['template'] = bo
    return CACHE['template']


def maps():
    if 'maps' not in CACHE:
        raw = torch.load(FEAT_MAPS, map_location='cpu', weights_only=True)
        CACHE['maps'] = {k: (v['weight'].double().to(fpc.dev), v['bias'].double().to(fpc.dev)) for k, v in raw.items()}
        print('feature maps', FEAT_MAPS, sorted(CACHE['maps']), flush=True)
    return CACHE['maps']


def feature_cond_record(kind, small, large, video, obj, start):
    x = fpc.prep(video.frames[start])          # Small's own prompt frame
    mask = video.labels(start)[0] == obj        # the GT prompt mask
    _, fs, ft = fpc.small_inputs(small, x)
    fhat = fpc.apply_map(kind, fs, ft, *maps()[kind])
    blank = torch.zeros_like(x)                 # Large gets no RGB of the prompt frame
    return fpc.cond_memory(large, blank, template(large), fhat, mask, start, len(video.frames))


_run_case = live.run_case


def run_case(args, video, name, obj, start, end, path, fractions, methods, sources, small, base, metrics):
    CURRENT.clear()
    kinds = {spec[0].split(':')[1] for spec in methods.values() if spec[0].startswith('fcond:')}
    for kind in sorted(kinds):
        CURRENT[kind] = feature_cond_record(kind, small, base, video, obj, start)
    CURRENT['frame'] = start
    return _run_case(args, video, name, obj, start, end, path, fractions, methods, sources, small, base, metrics)


live.run_case = run_case
_resolve = jf_eval.Sources.resolve


def resolve(self, name, s, t):
    if name.startswith('fcond:'):
        _, kind, inner = name.split(':', 2)
        a, b = resolve(self, inner, s, t)
        cond = s.is_conditioning[0, 0].to(a.device)
        frames = s.frame_indices[0, 0].to(a.device)[cond].tolist()
        if frames != [CURRENT['frame']]:
            raise RuntimeError(f'conditioning frames {frames}, prompt {CURRENT["frame"]}')
        a = a.clone()
        a[cond] = CURRENT[kind].to(a.device, a.dtype)
        return a, b
    return _resolve(self, name, s, t)


jf_eval.Sources.resolve = resolve

if __name__ == '__main__':
    live.main()
