#!/usr/bin/env python3
"""Live Small -> target handoff with closed-form linear maps (target: Large or Base+).

Runs on gpu-server with the design review's live evaluator, unchanged (unseen_eval + unseen_more):
same PUMaVOS / M3-VOS cases, object start (first GT-visible frame), switch = start + fraction *
(end - start), first-frame GT prompt only, GT-visible post-switch J&F, shared target backbone
features and the past-RGB guard. This file only adds:

  * LIN_TARGET=large swaps the Base+ predictor for sam2.1_hiera_large (as unseen_large.py);
    the 'base' column of each case then holds the target's own full run.
  * source tokens  lin:<pair>:<spatial>:<pointer>:<group>[:<gain>]  with group shared|cond|rest,
    applied in FP32 with TF32 disabled to Small's exported state (assemble hands spatial off in BF16
    and pointers in FP32). Mapper file: LIN_MAPPERS (large_closed_form.py solve output). Optional
    gain rescales each record's spatial deviations from its channel mean: vm = per-channel and
    vs = scalar variance-matched gain from fit data (LIN_GAINS, variance_gain.py), or a number.
  * token 'paper' (r2 epoch 26, the paper's Translator), defined as in unseen_large.py.
  * token  strip:lin:S2B:<spatial>:<pointer>:shared[:<gain>]  (v5, Small -> Base+ only): Small's no-object
    embedding is taken out of its flagged records, the map is applied, Base+'s embedding and no-object pointer
    are put back (strip_translate.py). Maps from LIN_STRIP_MAPPERS (sb_strip_closed_form.py solve, with its
    `strip` block), gain 'vm' / 'vs' from LIN_STRIP_GAINS (sb_strip_closed_form.py gain). Other tokens are
    unchanged from v4.
  * diagnostic token  mix:<w>:<source>  = target + w * (source - target): the source's error scaled
    by w (oracle; for sensitivity curves only).
  * diagnostic tokens  roll:<source>, noise:<source>, bias:<source>: the source's spatial error kept in
    size but changed in form (see resolve; oracle).

Outputs: $LIN_RUN/runs/unseen/<tag>/cases/<video>_<object>.json (unseen_eval schema).

  LIN_RUN=... LIN_MAPPERS=... LIN_TARGET=large python large_vos_eval.py --dataset pumavos --tag T \\
      --fractions 0.25,0.5,0.75 --method affine=lin:S2L:affine:affine:shared ...
"""
import os
from pathlib import Path

import torch
import torch.nn.functional as F

RUN = Path(os.environ["LIN_RUN"])
MAPPERS = Path(os.environ["LIN_MAPPERS"])
TARGET = os.environ.get("LIN_TARGET", "large")
if TARGET not in ("large", "base"):
    raise ValueError("LIN_TARGET must be large or base")
PAPER = ("/workspace/j700qtcgrg/CMMT-training-contracts/runs/r2-20261009T043718Z/r2-gpu-nccl-20261009T074116Z/"
         "training/delivery-final-validation-r2/best_validation_r2_weights.pth")

import jf_eval  # noqa: E402
import strip_translate  # noqa: E402
import unseen_eval as live  # noqa: E402
import unseen_more  # noqa: E402,F401  (installs run_case with pin/recent/orig tokens)

live.ROOT = RUN

if TARGET == "large":
    import sam2.build_sam as build_sam
    _build = build_sam.build_sam2_video_predictor

    def build(config, checkpoint, **kw):
        if "hiera_b+" in config:
            config, checkpoint = "configs/sam2.1/sam2.1_hiera_l.yaml", str(live.CHECKPOINTS / "sam2.1_hiera_large.pt")
            print("target predictor: Large", checkpoint, flush=True)
        return _build(config, checkpoint, **kw)

    build_sam.build_sam2_video_predictor = build

_resolve = jf_eval.Sources.resolve
_cache = {}


def _maps():
    if "maps" not in _cache:
        payload = torch.load(MAPPERS, map_location="cpu", weights_only=True)
        _cache["maps"], _cache["contract"] = payload["maps"], payload["contract"]
        print("linear mappers", MAPPERS, flush=True)
    return _cache["maps"]


def _gain(pair, spatial, spec, device):
    """'vm': per-channel variance-matched gain from fit data (variance_gain.py); 'vs': its scalar."""
    if "gains" not in _cache:
        _cache["gains"] = torch.load(os.environ["LIN_GAINS"], map_location="cpu", weights_only=True)
        _cache["gain_report"] = __import__("json").loads(Path(os.environ["LIN_GAINS"]).with_suffix(".json").read_text())
        print("contrast gains", os.environ["LIN_GAINS"], flush=True)
    key = f"{pair}:{spatial}"
    if spec == "vm":
        return _cache["gains"][key].to(device)[None, :, None, None]
    if spec == "vs":
        return torch.tensor(_cache["gain_report"]["maps"][key]["gain_scalar"], device=device)
    return torch.tensor(float(spec), device=device)


def linear(device, name, s):
    """lin:<pair>:<spatial>:<pointer>:<group>[:<gain>]; gain rescales each record's spatial deviations."""
    parts = name.split(":")
    _, pair, spatial, pointer, group = parts[:5]
    gain = parts[5] if len(parts) > 5 else None
    if pair[0] != "S" or pair[-1] != ("L" if TARGET == "large" else "B"):
        raise ValueError(f"{pair} does not map Small to the {TARGET} target")
    maps = _maps()[pair]
    sp, pt = maps["spatial"][spatial][group], maps["pointer"][pointer][group]
    x = s.spatial_memory[0, 0].to(device).float()
    p = s.object_pointer[0, 0].to(device).float()
    flags = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        w = sp["weight"].to(device)
        kernel = w[:576].reshape(3, 3, 64, 64).permute(3, 2, 0, 1).contiguous()
        mean = x.mean((2, 3))
        out = F.conv2d(x, kernel, sp["bias"].to(device), padding=1) + (mean @ w[576:640])[:, :, None, None]
        if gain is not None:
            center = out.mean((2, 3), keepdim=True)
            out = center + _gain(pair, spatial, gain, device) * (out - center)
        ptr = torch.cat((p, mean), 1) @ pt["weight"].to(device) + pt["bias"].to(device)
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = flags
    if not torch.isfinite(out).all() or not torch.isfinite(ptr).all():
        raise ValueError("nonfinite linear translation")
    return out, ptr


def _strip_payload():
    if "strip" not in _cache:
        path = os.environ["LIN_STRIP_MAPPERS"]
        _cache["strip"] = torch.load(path, map_location="cpu", weights_only=True)
        gates = {k: v for k, v in _cache["strip"]["strip"].items() if isinstance(v, bool)}
        print("strip mappers", path, gates, flush=True)
    return _cache["strip"]


def _strip_gain(spatial, spec, device):
    """'vm' / 'vs' from LIN_STRIP_GAINS (sb_strip_closed_form.py gain), or a number."""
    if "strip_gains" not in _cache:
        path = Path(os.environ["LIN_STRIP_GAINS"])
        _cache["strip_gains"] = torch.load(path, map_location="cpu", weights_only=True)
        _cache["strip_gain_report"] = __import__("json").loads(path.with_suffix(".json").read_text())
        print("strip contrast gains", path, flush=True)
    key = f"S2B:{spatial}"
    if spec == "vm":
        return _cache["strip_gains"][key].to(device)[None, :, None, None]
    if spec == "vs":
        return torch.tensor(_cache["strip_gain_report"]["maps"][key]["gain_scalar"], device=device)
    return torch.tensor(float(spec), device=device)


def strip_linear(device, name, s):
    """strip:lin:S2B:<spatial>:<pointer>:shared[:<gain>] -> (spatial [K,64,64,64], pointer [K,256]) in FP32."""
    parts = name.split(":")
    if TARGET != "base" or len(parts) < 5 or parts[:2] != ["lin", "S2B"] or parts[4] != "shared":
        raise ValueError(f"strip: needs lin:S2B:<spatial>:<pointer>:shared[:<gain>] with the Base+ target, got {name}")
    spatial, pointer = parts[2], parts[3]
    payload = _strip_payload()
    maps = payload["maps"]["S2B"]
    x = s.spatial_memory[0, 0].to(device).float()
    p = s.object_pointer[0, 0].to(device).float()
    cond = s.is_conditioning[0, 0].to(device).bool()
    flags = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        gain = _strip_gain(spatial, parts[5], device) if len(parts) > 5 else None
        res = strip_translate.translate(x, p, cond, maps["spatial"][spatial]["shared"], maps["pointer"][pointer]["shared"],
                                        payload["strip"], gain)
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = flags
    out, ptr = res["raw"], res["ptr"]
    if not torch.isfinite(out).all() or not torch.isfinite(ptr).all():
        raise ValueError("nonfinite strip translation")
    _cache["strip_calls"] = calls = _cache.get("strip_calls", 0) + 1
    if calls <= 6 or calls % 200 == 0:  # how many of Small's records the live state flags as no-object
        print(f"strip call {calls}: {int(res['flag'].sum())}/{len(p)} records flagged, conditioning flagged "
              f"{int((res['flag'] & cond).sum())}", flush=True)
    return out, ptr


def resolve(self, name, s, t):
    if name.startswith("strip:"):
        return strip_linear(self.device, name[len("strip:"):], s)
    if name.startswith("lin:"):
        return linear(self.device, name, s)
    if name.startswith("mix:"):
        # Diagnostic only (uses the target's own state): mix:<w>:<source> = target + w * (source - target),
        # i.e. the source's error scaled by w. Not a transfer method.
        _, weight, inner = name.split(":", 2)
        a, b = resolve(self, inner, s, t)
        x, p = t.spatial_memory[0, 0].to(self.device).float(), t.object_pointer[0, 0].to(self.device).float()
        return x + float(weight) * (a - x), p + float(weight) * (b - p)
    if name.split(":", 1)[0] in ("roll", "noise", "bias"):
        # Diagnostic only: the source's spatial error e = source - target, changed in form.
        #   roll:<source>   e shifted by half the map in both axes (same statistics, no longer aligned with the scene)
        #   noise:<source>  Gaussian e with the same per-record, per-channel mean square (seed 0)
        #   bias:<source>   only e's per-record, per-channel spatial mean
        # Pointers are the source's.
        kind, inner = name.split(":", 1)
        a, b = resolve(self, inner, s, t)
        x = t.spatial_memory[0, 0].to(self.device).float()
        e = a - x
        if kind == "roll":
            e = torch.roll(e, shifts=(e.shape[2] // 2, e.shape[3] // 2), dims=(2, 3))
        elif kind == "noise":
            g = torch.Generator(device=e.device).manual_seed(0)
            e = e.square().mean((2, 3), keepdim=True).sqrt() * torch.randn(e.shape, generator=g, device=e.device)
        else:
            e = e.mean((2, 3), keepdim=True).expand_as(e)
        return x + e, b
    if name == "paper":
        if getattr(self, "paper", None) is None:
            from vos_memory_inspector.state_training.trainer import restore_model
            raw = torch.load(PAPER, map_location="cpu", weights_only=True)
            self.paper = restore_model("transformer", raw).to(self.device).float().eval()
        x, p = s.spatial_memory[0, 0].to(self.device).float(), s.object_pointer[0, 0].to(self.device).float()
        a, b = self.paper.translate_tensors(x[None, None], p[None, None])
        return a[0, 0], b[0, 0]
    return _resolve(self, name, s, t)


jf_eval.Sources.resolve = resolve

if __name__ == "__main__":
    print("target", TARGET, "run", RUN, flush=True)
    live.main()
