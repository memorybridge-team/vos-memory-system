#!/usr/bin/env python3
"""
전자공학회 논문 동일 데이터셋(Fit: LVOSv2+MOSEv2, Test: PUMaVOS + VOST) 기반
192D 영공간 / 256D Fuser 선형 변환 J&F 평가 실험 (50% 전환, S->B+ 및 S->L).

비교 방법 (전부 1x1 closed-form Ridge, Wx + b):
  - small_only        : Source(Small) 단독
  - target_native     : Target(Base+ 또는 Large) 단독 (Full Replay 상한)
  - direct            : Small 64D 메모리 그대로 복사
  - mem_64d           : 기존 단순 Wx+b (64D -> 64D, 모든 슬롯)
  - null_192d         : out_proj가 버리는 순수 192D 영공간만 (192D -> 64D, 모든 슬롯)
  - fuser_256d_all    : out_proj 직전 256D Fuser (256D -> 64D, 모든 슬롯)
  - fuser_256d_cond   : 하이브리드 — 최초 프레임 1장만 256D Fuser -> 64D, 최근 6프레임은 64D -> 64D
  - pix_256d_cond_me  : 최초 프레임 1장 256D pix_feat -> Target MemoryEncoder, 최근 6프레임은 64D -> 64D
"""

import argparse
import gc
import json
import os
import re
import time
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from sam2.build_sam import build_sam2_video_predictor
from jf_eval import fresh
from vos_memory_inspector.sam2_state import (
    canonicalize_sam2_inference_state,
    inject_sam2_canonical_state,
)
from vos_memory_inspector.vos_metrics import load_official_metrics

CKPT_DIR = Path("/workspace/j700qtcgrg/CMMT/checkpoints")
LVOS_TRAIN = Path("/workspace/j700qtcgrg/CMMT/data/LVOSv2/extracted/train")
MOSE_TRAIN = Path("/workspace/j700qtcgrg/CMMT/data/MOSEv2/extracted/train")
PUMAVOS_ROOT = Path("/workspace/j700qtcgrg/CMMT/data/PUMaVOS/extracted/PUBLIC_PUMaVOS")
VOST_ROOT = Path("/workspace/j700qtcgrg/datasets/VOST/extracted/VOST")

RUN_ROOT = Path("/workspace/exp-ieie-192d-20261211")
TENSORS = (
    "spatial_memory",
    "object_pointer",
    "presence_logits",
    "frame_indices",
    "slot_order",
    "is_conditioning",
    "validity",
)

MODELS = {
    "S": ("configs/sam2.1/sam2.1_hiera_s.yaml", CKPT_DIR / "sam2.1_hiera_small.pt"),
    "B+": ("configs/sam2.1/sam2.1_hiera_b+.yaml", CKPT_DIR / "sam2.1_hiera_base_plus.pt"),
    "L": ("configs/sam2.1/sam2.1_hiera_l.yaml", CKPT_DIR / "sam2.1_hiera_large.pt"),
}

ALPHAS = [0.0, 1e-6, 1e-4, 1e-2, 1e-1]
IMG_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMG_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def natural(path: Path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path.stem)]


def read_label(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode in ("P", "L", "I", "I;16"):
            return np.array(image)
        if image.mode == "1":
            return np.array(image).astype(np.uint8)
        rgb = np.array(image.convert("RGB")).astype(np.int64)
        return rgb[..., 0] * 65536 + rgb[..., 1] * 256 + rgb[..., 2]


class Video:
    def __init__(self, dataset: str, name: str):
        if dataset == "pumavos":
            base = PUMAVOS_ROOT
            self.ignore = None
        elif dataset == "vost":
            base = VOST_ROOT
            self.ignore = 255
        else:
            raise ValueError(dataset)
        self.dataset = dataset
        self.name = name
        self.frames = sorted(
            [p for p in (base / "JPEGImages" / name).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")],
            key=natural,
        )
        index = {p.stem: i for i, p in enumerate(self.frames)}
        self.masks = {
            index[p.stem]: p
            for p in (base / "Annotations" / name).iterdir()
            if p.suffix == ".png" and p.stem in index
        }
        with Image.open(self.masks[min(self.masks)]) as image:
            self.height, self.width = image.height, image.width

    def labels(self, frame: int):
        path = self.masks.get(frame)
        if path is None:
            return None
        label = read_label(path)
        void = (label == self.ignore) if self.ignore is not None else np.zeros(label.shape, dtype=bool)
        return label, void

    def objects(self):
        first = {}
        for frame in sorted(self.masks):
            label, void = self.labels(frame)
            for value in np.unique(label[~void]):
                if value != 0:
                    first.setdefault(int(value), frame)
        end = len(self.frames) - 1
        return [(obj, start, end) for obj, start in sorted(first.items()) if end - start >= 8]


class Frames:
    MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

    def __init__(self, video: Video, size: int):
        self.paths = video.frames
        self.size = size
        self.height, self.width = video.height, video.width
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index: int):
        if index not in self.cache:
            with Image.open(self.paths[index]) as image:
                data = image.convert("RGB").resize((self.size, self.size))
                x = torch.from_numpy(np.asarray(data, dtype=np.float32).copy() / 255.0).permute(2, 0, 1)
            self.cache[index] = (x - self.MEAN) / self.STD
            while len(self.cache) > 2:
                self.cache.popitem(last=False)
        return self.cache[index]


def list_dataset_videos(dataset: str):
    if dataset == "pumavos":
        return sorted([d.name for d in (PUMAVOS_ROOT / "Annotations").iterdir() if d.is_dir()])
    if dataset == "vost":
        return [line.strip() for line in (VOST_ROOT / "ImageSets/val.txt").read_text().splitlines() if line.strip()]
    raise ValueError(dataset)


def active_state(state, num_maskmem=7, max_obj_ptrs=16):
    valid = state.validity[0, 0]
    cond = state.is_conditioning[0, 0]
    frames = state.frame_indices[0, 0]
    keep = set(torch.where(valid & cond)[0].tolist())
    recent = sorted(
        [(int(frames[i]), i) for i in torch.where(valid & ~cond)[0].tolist()],
        reverse=True,
    )
    keep.update(i for _, i in recent[: max(num_maskmem - 1, max_obj_ptrs - len(keep))])
    keep = sorted(keep)
    fields = {}
    for name in TENSORS:
        old = getattr(state, name).detach().cpu()
        fields[name] = old[0, 0, keep][None, None].clone()
    fields["slot_order"] = torch.arange(len(keep))[None, None]
    metadata = {k: v for k, v in state.metadata.items() if k != "preserved_pred_masks"}
    return replace(state, **fields, metadata=metadata).validate()


def score_frame(video: Video, frame: int, mask: np.ndarray, obj: int, metrics):
    item = video.labels(frame)
    if item is None:
        return None
    label, void = item
    target = (label == obj) & ~void
    return (
        float(metrics.db_eval_iou(target, mask, void)),
        float(metrics.db_eval_boundary(target, mask, void)),
        bool(target.any()),
    )


def summarize_window(scores: dict, frame_filter):
    rows = [scores[f] for f in sorted(scores) if frame_filter(f) and scores[f][2]]
    if not rows:
        return {"J": None, "F": None, "JF": None, "n": 0}
    j = 100.0 * sum(r[0] for r in rows) / len(rows)
    f = 100.0 * sum(r[1] for r in rows) / len(rows)
    return {"J": j, "F": f, "JF": 0.5 * (j + f), "n": len(rows)}


# --------------------------- Part 1: Fit ---------------------------

def collect_fit_samples(n_lvos=200, n_mose=200):
    samples = []
    for ds_name, root, n_take in [("lvos", LVOS_TRAIN, n_lvos), ("mose", MOSE_TRAIN, n_mose)]:
        vids = sorted([d.name for d in (root / "Annotations").iterdir() if d.is_dir()])
        idxs = np.linspace(0, len(vids) - 1, min(n_take, len(vids)), dtype=int)
        for idx in idxs:
            v = vids[idx]
            ann_dir = root / "Annotations" / v
            img_dir = root / "JPEGImages" / v
            for ann_path in sorted(ann_dir.glob("*.png"), key=natural):
                label = read_label(ann_path)
                ids = [int(x) for x in np.unique(label) if 0 < x < 255]
                if ids:
                    img_path = img_dir / (ann_path.stem + ".jpg")
                    if img_path.exists():
                        samples.append((ds_name, v, ids[0], img_path, ann_path))
                        break
    return samples


def collect_eval_prompt_samples(dataset: str):
    samples = []
    for vname in list_dataset_videos(dataset):
        video = Video(dataset, vname)
        for obj, start, _ in video.objects():
            samples.append((dataset, vname, obj, video.frames[start], video.masks[start]))
    return samples


def load_img_mask_1024(img_path: Path, ann_path: Path, obj_id: int):
    img = Image.open(img_path).convert("RGB").resize((1024, 1024), Image.BILINEAR)
    img_t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    img_t = (img_t - IMG_MEAN) / IMG_STD
    label = read_label(ann_path)
    mask_bin = (label == obj_id).astype(np.float32)
    mask_1024 = F.interpolate(
        torch.from_numpy(mask_bin).unsqueeze(0).unsqueeze(0), size=(1024, 1024), mode="nearest"
    )
    return img_t, mask_1024


def compute_null_basis(out_proj_weight: torch.Tensor):
    W = out_proj_weight.detach().double().reshape(64, 256)
    _, _, Vh = torch.linalg.svd(W, full_matrices=True)
    return Vh[:64, :].T.contiguous().float(), Vh[64:, :].T.contiguous().float()


@torch.no_grad()
def extract_features(model_key: str, samples, device: torch.device):
    cfg, ckpt = MODELS[model_key]
    predictor = build_sam2_video_predictor(cfg, str(ckpt), device=device)
    predictor.eval()
    buf = {}

    def hook_fuser(module, inp, out):
        buf["fuser"] = out.detach()

    h = predictor.memory_encoder.fuser.register_forward_hook(hook_fuser)
    pix_l, fuser_l, mem_l, ptr_l = [], [], [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _, _, oid, img_path, ann_path in samples:
            img_t, mask_1024 = load_img_mask_1024(img_path, ann_path, oid)
            img_t = img_t.to(device, non_blocking=True)
            mask_1024 = mask_1024.to(device, non_blocking=True)
            backbone_out = predictor.forward_image(img_t)
            _, vision_feats, _, feat_sizes = predictor._prepare_backbone_features(backbone_out)
            H, W = feat_sizes[-1]
            pix_feat = vision_feats[-1].permute(1, 2, 0).view(1, predictor.hidden_dim, H, W)
            high_res = [
                x.permute(1, 2, 0).view(x.size(1), x.size(2), *s)
                for x, s in zip(vision_feats[:-1], feat_sizes[:-1])
            ]
            _, high_res_masks, _, _, _, obj_ptr, obj_score = predictor._use_mask_as_output(
                pix_feat, high_res, mask_1024
            )
            maskmem_feats, _ = predictor._encode_new_memory(
                current_vision_feats=vision_feats,
                feat_sizes=feat_sizes,
                pred_masks_high_res=high_res_masks,
                object_score_logits=obj_score,
                is_mask_from_pts=False,
            )
            pix_l.append(pix_feat[0].permute(1, 2, 0).reshape(-1, 256).cpu().bfloat16())
            fuser_l.append(buf["fuser"][0].permute(1, 2, 0).reshape(-1, 256).cpu().bfloat16())
            mem_l.append(maskmem_feats[0].permute(1, 2, 0).reshape(-1, 64).cpu().bfloat16())
            ptr_l.append(obj_ptr[0].cpu().float())

    h.remove()
    V_row, V_null = compute_null_basis(predictor.memory_encoder.out_proj.weight.cpu())
    no_obj_sp = predictor.no_obj_embed_spatial.detach().cpu().float()
    no_obj_ptr = predictor.no_obj_ptr.detach().cpu().float()
    data = {
        "pix": torch.stack(pix_l, dim=0),
        "fuser": torch.stack(fuser_l, dim=0),
        "mem": torch.stack(mem_l, dim=0),
        "ptr": torch.stack(ptr_l, dim=0),
        "V_row": V_row,
        "V_null": V_null,
        "no_obj_embed_spatial": no_obj_sp,
        "no_obj_ptr": no_obj_ptr,
    }
    return predictor, data


def fit_ridge_gpu(X: torch.Tensor, Y: torch.Tensor, alpha: float, device: torch.device):
    d_in, d_out = X.shape[1], Y.shape[1]
    n = X.shape[0]
    chunk = 65536
    sum_x = torch.zeros(d_in, dtype=torch.float64, device=device)
    sum_y = torch.zeros(d_out, dtype=torch.float64, device=device)
    xtx = torch.zeros((d_in, d_in), dtype=torch.float64, device=device)
    xty = torch.zeros((d_in, d_out), dtype=torch.float64, device=device)
    for s in range(0, n, chunk):
        xb = X[s : s + chunk].to(device, dtype=torch.float64)
        yb = Y[s : s + chunk].to(device, dtype=torch.float64)
        sum_x += xb.sum(dim=0)
        sum_y += yb.sum(dim=0)
        xtx += xb.T @ xb
        xty += xb.T @ yb
    mu_x, mu_y = sum_x / n, sum_y / n
    G = xtx / n - torch.outer(mu_x, mu_x)
    C = xty / n - torch.outer(mu_x, mu_y)
    lam = alpha * (torch.trace(G).item() / d_in)
    if lam == 0.0:
        W = torch.linalg.pinv(G, rcond=1e-10) @ C
    else:
        W = torch.linalg.solve(G + lam * torch.eye(d_in, dtype=torch.float64, device=device), C)
    b = mu_y - mu_x @ W
    return W.cpu().float(), b.cpu().float()


def eval_r2(Y_pred: torch.Tensor, Y_true: torch.Tensor):
    yp, yt = Y_pred.double(), Y_true.double()
    sse = (yp - yt).square().sum().item()
    sst = (yt - yt.mean(dim=0, keepdim=True)).square().sum().item()
    cos = F.cosine_similarity(yp, yt, dim=-1).mean().item()
    return {"r2": 1.0 - sse / sst, "mse": sse / yt.numel(), "cos": cos}


def fit_select_ridge(X_tr, Y_tr, X_va, Y_va, device):
    best_a, best_mse = ALPHAS[0], float("inf")
    for a in ALPHAS:
        W, b = fit_ridge_gpu(X_tr, Y_tr, a, device)
        m = eval_r2(X_va.float() @ W + b, Y_va.float())
        if m["mse"] < best_mse:
            best_mse, best_a = m["mse"], a
    W, b = fit_ridge_gpu(torch.cat([X_tr, X_va], dim=0), torch.cat([Y_tr, Y_va], dim=0), best_a, device)
    return W, b, best_a


@torch.no_grad()
def pix_to_mem(predictor, pix_hat_flat_3d, samples, device):
    outs = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i, (_, _, oid, img_path, ann_path) in enumerate(samples):
            _, mask_1024 = load_img_mask_1024(img_path, ann_path, oid)
            mask_1024 = mask_1024.to(device)
            high_res = mask_1024.float() * 20.0 - 10.0
            mask_for_mem = torch.sigmoid(high_res) * 20.0 - 10.0
            pf = pix_hat_flat_3d[i].reshape(64, 64, 256).permute(2, 0, 1).unsqueeze(0).to(device)
            mo = predictor.memory_encoder(pf, mask_for_mem, skip_mask_sigmoid=True)
            outs.append(mo["vision_features"][0].permute(1, 2, 0).reshape(-1, 64).cpu().float())
    return torch.stack(outs, dim=0)


def run_fit():
    t0 = time.time()
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    fit_samples = collect_fit_samples(200, 200)
    puma_samples = collect_eval_prompt_samples("pumavos")
    vost_samples = collect_eval_prompt_samples("vost")
    all_samples = fit_samples + puma_samples + vost_samples
    n_fit = len(fit_samples)
    n_puma = len(puma_samples)
    n_vost = len(vost_samples)
    print(f"Fit={n_fit} (LVOS+MOSE), PUMaVOS={n_puma}, VOST={n_vost}", flush=True)

    # 80/20 stratified train/val split inside fit (every 5th sample -> val)
    val_mask = np.zeros(n_fit, dtype=bool)
    val_mask[4::5] = True
    tr_idx = torch.tensor(np.where(~val_mask)[0], dtype=torch.long)
    va_idx = torch.tensor(np.where(val_mask)[0], dtype=torch.long)

    feats = {}
    preds = {}
    for m in ["S", "B+", "L"]:
        tm = time.time()
        pred, data = extract_features(m, all_samples, device)
        feats[m] = data
        if m in ("B+", "L"):
            preds[m] = pred
        else:
            del pred
            torch.cuda.empty_cache()
        print(f"  Extracted {m} ({len(all_samples)} frames): {time.time()-tm:.1f}s", flush=True)

    V_null_S = feats["S"]["V_null"]
    Xs_mem = feats["S"]["mem"]
    Xs_fuser = feats["S"]["fuser"]
    Xs_null = torch.matmul(Xs_fuser.float(), V_null_S).bfloat16()
    Xs_pix = feats["S"]["pix"]
    Xs_ptr = feats["S"]["ptr"]

    mappers = {
        "S_V_null": V_null_S,
        "S_no_obj_embed_spatial": feats["S"]["no_obj_embed_spatial"],
        "S_no_obj_ptr": feats["S"]["no_obj_ptr"],
        "pairs": {},
    }
    offline_report = {}

    for tgt in ["B+", "L"]:
        pair = f"S->{tgt}"
        Yt_mem = feats[tgt]["mem"]
        Yt_pix = feats[tgt]["pix"]
        Yt_ptr = feats[tgt]["ptr"]

        def sp(T):
            return (
                T[tr_idx].reshape(-1, T.shape[-1]),
                T[va_idx].reshape(-1, T.shape[-1]),
                T[n_fit : n_fit + n_puma].reshape(-1, T.shape[-1]),
                T[n_fit + n_puma :].reshape(-1, T.shape[-1]),
            )

        Xm_tr, Xm_va, Xm_pu, Xm_vo = sp(Xs_mem)
        Xn_tr, Xn_va, Xn_pu, Xn_vo = sp(Xs_null)
        Xf_tr, Xf_va, Xf_pu, Xf_vo = sp(Xs_fuser)
        Xp_tr, Xp_va, Xp_pu, Xp_vo = sp(Xs_pix)
        Ym_tr, Ym_va, Ym_pu, Ym_vo = sp(Yt_mem)
        Yp_tr, Yp_va, Yp_pu, Yp_vo = sp(Yt_pix)

        Wm, bm, am = fit_select_ridge(Xm_tr, Ym_tr, Xm_va, Ym_va, device)
        Wn, bn, an = fit_select_ridge(Xn_tr, Ym_tr, Xn_va, Ym_va, device)
        Wf, bf, af = fit_select_ridge(Xf_tr, Ym_tr, Xf_va, Ym_va, device)
        Wp, bp, ap = fit_select_ridge(Xp_tr, Yp_tr, Xp_va, Yp_va, device)
        Wptr, bptr, aptr = fit_select_ridge(
            Xs_ptr[tr_idx], Yt_ptr[tr_idx], Xs_ptr[va_idx], Yt_ptr[va_idx], device
        )

        # Offline R^2 on PUMaVOS and VOST
        rep = {}
        for ds_label, Xm_e, Xn_e, Xf_e, Xp_e, Ym_e, ds_samps in [
            ("pumavos", Xm_pu, Xn_pu, Xf_pu, Xp_pu, Ym_pu, puma_samples),
            ("vost", Xm_vo, Xn_vo, Xf_vo, Xp_vo, Ym_vo, vost_samples),
        ]:
            pix_hat_3d = (Xp_e.float() @ Wp + bp).reshape(len(ds_samps), 4096, 256)
            mem_from_pix = pix_to_mem(preds[tgt], pix_hat_3d, ds_samps, device).reshape(-1, 64)
            rep[ds_label] = {
                "direct": eval_r2(Xm_e.float(), Ym_e.float()),
                "mem_64d": eval_r2(Xm_e.float() @ Wm + bm, Ym_e.float()),
                "null_192d": eval_r2(Xn_e.float() @ Wn + bn, Ym_e.float()),
                "fuser_256d": eval_r2(Xf_e.float() @ Wf + bf, Ym_e.float()),
                "pix_256d_me": eval_r2(mem_from_pix, Ym_e.float()),
            }
            r = rep[ds_label]
            print(
                f"  {pair} [{ds_label:<7}] R^2: direct={r['direct']['r2']:.4f} | "
                f"64D={r['mem_64d']['r2']:.4f} | Null192={r['null_192d']['r2']:.4f} | "
                f"Fuser256={r['fuser_256d']['r2']:.4f} (Δ={r['fuser_256d']['r2']-r['mem_64d']['r2']:+.4f}) | "
                f"Pix256->ME={r['pix_256d_me']['r2']:.4f}",
                flush=True,
            )

        offline_report[pair] = rep
        mappers["pairs"][pair] = {
            "W_mem": Wm, "b_mem": bm, "a_mem": am,
            "W_null": Wn, "b_null": bn, "a_null": an,
            "W_fuser": Wf, "b_fuser": bf, "a_fuser": af,
            "W_pix": Wp, "b_pix": bp, "a_pix": ap,
            "W_ptr": Wptr, "b_ptr": bptr, "a_ptr": aptr,
            "T_no_obj_embed_spatial": feats[tgt]["no_obj_embed_spatial"],
            "T_no_obj_ptr": feats[tgt]["no_obj_ptr"],
        }

    torch.save(mappers, RUN_ROOT / "mappers_192d.pt")
    (RUN_ROOT / "offline_r2.json").write_text(json.dumps(offline_report, indent=2))
    print(f"Saved mappers_192d.pt and offline_r2.json in {time.time()-t0:.1f}s", flush=True)


# --------------------------- Part 2: Live 50% Handoff J&F ---------------------------

def rollout_source_with_hooks(small, video: Video, obj: int, start: int, end: int, switch: int, metrics):
    """Small rollout 0..end with hooks capturing fuser_out(256D) and start pix_feat(256D)."""
    frames = Frames(video, small.image_size)
    state = fresh(small, frames)
    prompt = video.labels(start)[0] == obj

    last_fuser = [None]
    last_pix = [None]

    def hook_fuser(module, inp, out):
        last_fuser[0] = out.detach().cpu().bfloat16()

    def hook_memenc_pre(module, inp):
        last_pix[0] = inp[0].detach().cpu().bfloat16()

    h1 = small.memory_encoder.fuser.register_forward_hook(hook_fuser)
    h2 = small.memory_encoder.register_forward_pre_hook(hook_memenc_pre)

    scores = {}
    fuser_by_frame = {}
    pix_start = None
    exported = None

    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            small.add_new_mask(state, frame_idx=start, obj_id=1, mask=torch.as_tensor(prompt, dtype=torch.bool))
            for frame, ids, logits in small.propagate_in_video(
                state, start_frame_idx=start, max_frame_num_to_track=end - start
            ):
                if frame <= switch:
                    if last_fuser[0] is not None:
                        fuser_by_frame[frame] = last_fuser[0]
                    if frame == start and last_pix[0] is not None:
                        pix_start = last_pix[0]
                    # 오래된 fuser 캐시 제거 (start 및 switch-17..switch만 유지)
                    for old_f in list(fuser_by_frame):
                        if old_f != start and old_f < frame - 17:
                            del fuser_by_frame[old_f]

                mask = (logits[0, 0] > 0).cpu().numpy()
                val = score_frame(video, frame, mask, obj, metrics)
                if val is not None:
                    scores[frame] = val

                if frame == switch:
                    exported = active_state(
                        canonicalize_sam2_inference_state(state, switch_frame=frame, strict=True)
                    )

                store = state["output_dict_per_obj"][0]["non_cond_frame_outputs"]
                for old in [f for f in store if f < frame - 17]:
                    del store[old]
    finally:
        h1.remove()
        h2.remove()

    return scores, exported, fuser_by_frame, pix_start, prompt


def rollout_target_native(target, video: Video, obj: int, start: int, end: int, metrics):
    frames = Frames(video, target.image_size)
    state = fresh(target, frames)
    prompt = video.labels(start)[0] == obj
    scores = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        target.add_new_mask(state, frame_idx=start, obj_id=1, mask=torch.as_tensor(prompt, dtype=torch.bool))
        for frame, ids, logits in target.propagate_in_video(
            state, start_frame_idx=start, max_frame_num_to_track=end - start
        ):
            mask = (logits[0, 0] > 0).cpu().numpy()
            val = score_frame(video, frame, mask, obj, metrics)
            if val is not None:
                scores[frame] = val
            store = state["output_dict_per_obj"][0]["non_cond_frame_outputs"]
            for old in [f for f in store if f < frame - 17]:
                del store[old]
    return scores


def apply_linear_spatial(x_bchw: torch.Tensor, W: torch.Tensor, b: torch.Tensor):
    """x_bchw: [K, C_in, 64, 64] -> [K, 64, 64, 64]."""
    K, C, H, W_sp = x_bchw.shape
    flat = x_bchw.permute(0, 2, 3, 1).reshape(-1, C).float()
    out = flat @ W + b
    return out.reshape(K, H, W_sp, -1).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def build_translated_canonicals(
    small,
    target,
    canonical_s,
    fuser_by_frame: dict,
    pix_start: torch.Tensor,
    prompt_mask: np.ndarray,
    mp: dict,
    V_null_S: torch.Tensor,
    device: torch.device,
):
    """7개 handoff method용 canonical state 일괄 생성 + fuser 정합 sanity check."""
    x_mem = canonical_s.spatial_memory[0, 0].to(device).float()  # [K, 64, 64, 64]
    p_src = canonical_s.object_pointer[0, 0].to(device).float()  # [K, 256]
    cond = canonical_s.is_conditioning[0, 0].to(device)          # [K]
    valid = canonical_s.validity[0, 0].to(device)                # [K]
    fidxs = canonical_s.frame_indices[0, 0].tolist()             # list of K ints
    pres = canonical_s.presence_logits[0, 0].reshape(-1).to(device)  # [K]
    K = x_mem.shape[0]

    # fuser 스택 구성 [K, 256, 64, 64] (해당 프레임 fuser가 있는 슬롯)
    fuser_stack = torch.zeros((K, 256, 64, 64), device=device, dtype=torch.float32)
    has_fuser = torch.zeros(K, device=device, dtype=torch.bool)
    for k, f in enumerate(fidxs):
        if valid[k] and f in fuser_by_frame:
            fuser_stack[k] = fuser_by_frame[f][0].to(device=device, dtype=torch.float32)
            has_fuser[k] = True

    # Sanity check: cond slot의 fuser_out -> small.out_proj가 canonical_s.spatial_memory와 일치해야 함!
    cond_idxs = torch.where(cond & valid)[0].tolist()
    assert len(cond_idxs) == 1 and has_fuser[cond_idxs[0]], "Missing conditioning fuser_out!"
    ci = cond_idxs[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        check_mem = small.memory_encoder.out_proj(fuser_stack[ci : ci + 1])
    diff_max = float((check_mem[0].float() - x_mem[ci]).abs().max().item())
    if diff_max > 0.05:
        raise RuntimeError(f"Fuser alignment mismatch! max_abs_diff={diff_max:.4f}")

    # Linear maps
    Wm, bm = mp["W_mem"].to(device), mp["b_mem"].to(device)
    Wn, bn = mp["W_null"].to(device), mp["b_null"].to(device)
    Wf, bf = mp["W_fuser"].to(device), mp["b_fuser"].to(device)
    Wp, bp = mp["W_pix"].to(device), mp["b_pix"].to(device)
    Wptr, bptr = mp["W_ptr"].to(device), mp["b_ptr"].to(device)
    Vn = V_null_S.to(device)
    t_no_obj = mp["T_no_obj_embed_spatial"].to(device).view(1, 64, 1, 1)

    ptr_hat = p_src @ Wptr + bptr

    # 1. mem_64d (all slots)
    mem_64 = apply_linear_spatial(x_mem, Wm, bm)

    # 2. null_192d (all slots with fuser; occluded recent slots add target no_obj_embed_spatial)
    fuser_flat = fuser_stack.permute(0, 2, 3, 1).reshape(-1, 256)
    null_flat = fuser_flat @ Vn  # [K*4096, 192]
    mem_null = (null_flat @ Wn + bn).reshape(K, 64, 64, 64).permute(0, 3, 1, 2).contiguous()
    # 3. fuser_256d_all
    mem_f256 = (fuser_flat @ Wf + bf).reshape(K, 64, 64, 64).permute(0, 3, 1, 2).contiguous()

    # Recent occluded slots (~cond & pres <= 0) need target no_obj_embed_spatial because fuser is pre-occlusion
    occ_recent = (~cond) & valid & (pres <= 0.0)
    if occ_recent.any():
        mem_null[occ_recent] = mem_null[occ_recent] + t_no_obj
        mem_f256[occ_recent] = mem_f256[occ_recent] + t_no_obj
    # Fallback if any slot lacked fuser
    missing = ~has_fuser
    if missing.any():
        mem_null[missing] = mem_64[missing]
        mem_f256[missing] = mem_64[missing]

    # 4. fuser_256d_cond (cond slot만 256D Fuser, 나머지 recent 6프레임은 64D)
    mem_f256_cond = mem_64.clone()
    mem_f256_cond[ci] = mem_f256[ci]

    # 5. pix_256d_cond_me (cond slot만 256D pix_feat -> Target MemoryEncoder, 나머지 64D)
    mem_pix_cond = mem_64.clone()
    assert pix_start is not None, "Missing start pix_feat!"
    pf_s = pix_start[0].to(device).float().permute(1, 2, 0).reshape(-1, 256)
    pf_t_hat = (pf_s @ Wp + bp).reshape(64, 64, 256).permute(2, 0, 1).unsqueeze(0)
    mask_1024 = F.interpolate(
        torch.from_numpy(prompt_mask.astype(np.float32)).unsqueeze(0).unsqueeze(0),
        size=(1024, 1024),
        mode="nearest",
    ).to(device)
    high_res = mask_1024 * 20.0 - 10.0
    mask_for_mem = torch.sigmoid(high_res) * 20.0 - 10.0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        mo = target.memory_encoder(pf_t_hat, mask_for_mem, skip_mask_sigmoid=True)
    mem_pix_cond[ci] = mo["vision_features"][0].float()

    def make_can(sp_t, ptr_t):
        return canonical_s.with_continuous(
            spatial_memory=sp_t[None, None].bfloat16().cpu(),
            object_pointer=ptr_t[None, None].float().cpu(),
            presence_logits=canonical_s.presence_logits.clone(),
            positional_information={"policy": "regenerate_at_target"},
        )

    return [
        ("direct", make_can(x_mem, p_src)),
        ("mem_64d", make_can(mem_64, ptr_hat)),
        ("null_192d", make_can(mem_null, ptr_hat)),
        ("fuser_256d_all", make_can(mem_f256, ptr_hat)),
        ("fuser_256d_cond", make_can(mem_f256_cond, ptr_hat)),
        ("pix_256d_cond_me", make_can(mem_pix_cond, ptr_hat)),
    ], diff_max


def run_continuations(target, video: Video, canonicals, switch: int, obj: int, end: int, metrics):
    """Exact same shared-backbone + past-RGB-guard continuation loop as unseen_eval.py."""
    frames = Frames(video, target.image_size)
    original = target._get_image_feature
    cache = {}

    def feature(state, frame_idx, batch_size):
        if frame_idx <= switch:
            raise RuntimeError("past RGB requested")
        if frame_idx in cache:
            state["cached_features"] = {frame_idx: cache[frame_idx]}
        result = original(state, frame_idx, batch_size)
        cache.clear()
        cache[frame_idx] = state["cached_features"][frame_idx]
        return result

    target._get_image_feature = feature
    output = {m: {} for m, _ in canonicals}
    generators = {}
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for method, canonical in canonicals:
                state = fresh(target, frames)
                inject_sam2_canonical_state(canonical, predictor=target, inference_state=state)
                generators[method] = (
                    state,
                    target.propagate_in_video(
                        state, start_frame_idx=switch + 1, max_frame_num_to_track=end - switch - 1
                    ),
                )
            for expected in range(switch + 1, end + 1):
                for method, (state, gen) in generators.items():
                    position, ids, logits = next(gen)
                    if position != expected:
                        raise RuntimeError(f"timeline mismatch: {position} != {expected}")
                    mask = (logits[0, 0] > 0).cpu().numpy()
                    val = score_frame(video, position, mask, obj, metrics)
                    if val is not None:
                        output[method][position] = val
                    store = state["output_dict_per_obj"][0]["non_cond_frame_outputs"]
                    for old in [f for f in store if f < position - 17]:
                        del store[old]
    finally:
        target._get_image_feature = original
        for _, gen in generators.values():
            gen.close()
    return output


def summarize_dataset(case_dir: Path, target_key: str, dataset: str):
    files = sorted(case_dir.glob("*.json"))
    methods = [
        "small_only",
        "target_native",
        "direct",
        "mem_64d",
        "null_192d",
        "fuser_256d_all",
        "fuser_256d_cond",
        "pix_256d_cond_me",
    ]
    cases = [json.loads(f.read_text()) for f in files]
    if not cases:
        return

    summary = {"target": target_key, "dataset": dataset, "n_cases": len(cases), "methods": {}}
    lines = [
        f"# S->{target_key} on {dataset.upper()} (50% switch, n={len(cases)} cases)",
        "",
        "| Method | J | F | **J&F** | Δ vs Target | Δ vs 64D | +1…6 J&F | +7…16 J&F | +17…100 J&F | +101… J&F | Collapse(<-20) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    t_all = [c["methods"]["target_native"]["all"]["JF"] for c in cases if c["methods"]["target_native"]["all"]["JF"] is not None]
    m64_all = [c["methods"]["mem_64d"]["all"]["JF"] for c in cases if c["methods"]["mem_64d"]["all"]["JF"] is not None]

    for m in methods:
        valid_c = [c for c in cases if c["methods"][m]["all"]["JF"] is not None]
        j_m = float(np.mean([c["methods"][m]["all"]["J"] for c in valid_c]))
        f_m = float(np.mean([c["methods"][m]["all"]["F"] for c in valid_c]))
        jf_m = float(np.mean([c["methods"][m]["all"]["JF"] for c in valid_c]))
        d_t = [c["methods"][m]["all"]["JF"] - c["methods"]["target_native"]["all"]["JF"] for c in valid_c]
        d_64 = [c["methods"][m]["all"]["JF"] - c["methods"]["mem_64d"]["all"]["JF"] for c in valid_c]
        collapse = int(sum(x < -20.0 for x in d_t))

        w_vals = {}
        for wk in ["w1_6", "w7_16", "w17_100", "w101p"]:
            ws = [c["methods"][m][wk]["JF"] for c in cases if c["methods"][m][wk]["JF"] is not None]
            w_vals[wk] = float(np.mean(ws)) if ws else None

        summary["methods"][m] = {
            "J": j_m,
            "F": f_m,
            "JF": jf_m,
            "delta_vs_target": float(np.mean(d_t)),
            "delta_vs_64d": float(np.mean(d_64)),
            "collapse_lt_m20": collapse,
            "windows": w_vals,
        }

        def fmt(v):
            return f"{v:.2f}" if v is not None else "—"

        lines.append(
            f"| {m} | {j_m:.2f} | {f_m:.2f} | **{jf_m:.2f}** | "
            f"{np.mean(d_t):+.2f} | {np.mean(d_64):+.2f} | "
            f"{fmt(w_vals['w1_6'])} | {fmt(w_vals['w7_16'])} | {fmt(w_vals['w17_100'])} | {fmt(w_vals['w101p'])} | "
            f"{collapse}/{len(valid_c)} |"
        )

    out_prefix = RUN_ROOT / f"summary_S2{target_key.replace('+', 'p')}_{dataset}"
    out_prefix.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    out_prefix.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines) + "\n", flush=True)


def run_eval(target_key: str, datasets: list, limit: int = 0):
    device = torch.device("cuda")
    pair = f"S->{target_key}"
    payload = torch.load(RUN_ROOT / "mappers_192d.pt", map_location="cpu", weights_only=True)
    mp = payload["pairs"][pair]
    V_null_S = payload["S_V_null"]

    metrics, reason = load_official_metrics()
    if metrics is None:
        raise RuntimeError(f"Official J&F metrics unavailable: {reason}")

    s_cfg, s_ckpt = MODELS["S"]
    t_cfg, t_ckpt = MODELS[target_key]
    small = build_sam2_video_predictor(s_cfg, str(s_ckpt), device=device)
    target = build_sam2_video_predictor(t_cfg, str(t_ckpt), device=device)
    small.eval()
    target.eval()
    print(f"Loaded S and {target_key} on {torch.cuda.get_device_name(device)}", flush=True)

    for dataset in datasets:
        case_dir = RUN_ROOT / f"cases_S2{target_key.replace('+', 'p')}_{dataset}"
        case_dir.mkdir(parents=True, exist_ok=True)
        vnames = list_dataset_videos(dataset)
        if limit > 0:
            vnames = vnames[:limit]

        total_cases = 0
        for vi, vname in enumerate(vnames):
            video = Video(dataset, vname)
            objs = video.objects()
            for obj, start, end in objs:
                case_path = case_dir / f"{vname}_obj{obj}.json"
                if case_path.exists():
                    total_cases += 1
                    continue

                t0 = time.time()
                switch = start + int(0.5 * (end - start))
                if switch >= end:
                    continue

                s_scores, can_s, fuser_by_f, pix_start, prompt = rollout_source_with_hooks(
                    small, video, obj, start, end, switch, metrics
                )
                t_scores = rollout_target_native(target, video, obj, start, end, metrics)
                canonicals, fuser_diff = build_translated_canonicals(
                    small, target, can_s, fuser_by_f, pix_start, prompt, mp, V_null_S, device
                )
                cont_scores = run_continuations(target, video, canonicals, switch, obj, end, metrics)

                all_raw = {"small_only": s_scores, "target_native": t_scores, **cont_scores}
                methods_out = {}
                for mname, sc in all_raw.items():
                    methods_out[mname] = {
                        "all": summarize_window(sc, lambda f, sw=switch: f > sw),
                        "f1": summarize_window(sc, lambda f, sw=switch: f == sw + 1),
                        "w1_6": summarize_window(sc, lambda f, sw=switch: sw + 1 <= f <= sw + 6),
                        "w7_16": summarize_window(sc, lambda f, sw=switch: sw + 7 <= f <= sw + 16),
                        "w17_100": summarize_window(sc, lambda f, sw=switch: sw + 17 <= f <= sw + 100),
                        "w101p": summarize_window(sc, lambda f, sw=switch: f >= sw + 101),
                    }

                rec = {
                    "dataset": dataset,
                    "video": vname,
                    "obj": obj,
                    "start": start,
                    "switch": switch,
                    "end": end,
                    "fuser_sanity_max_diff": fuser_diff,
                    "elapsed_sec": round(time.time() - t0, 2),
                    "methods": methods_out,
                }
                case_path.write_text(json.dumps(rec, indent=1))
                total_cases += 1

                def gjf(m):
                    v = methods_out[m]["all"]["JF"]
                    return f"{v:5.1f}" if v is not None else "  —  "

                print(
                    f"[{pair} {dataset} {vi+1:02d}/{len(vnames)}] {vname}:obj{obj} (sw={switch}/{end}, {rec['elapsed_sec']:.1f}s, diff={fuser_diff:.4f}) | "
                    f"T={gjf('target_native')} | 64D={gjf('mem_64d')} | N192={gjf('null_192d')} | "
                    f"F256all={gjf('fuser_256d_all')} | F256c={gjf('fuser_256d_cond')} | Pix={gjf('pix_256d_cond_me')}",
                    flush=True,
                )
                gc.collect()
                torch.cuda.empty_cache()

        summarize_dataset(case_dir, target_key, dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fit", "eval"], required=True)
    parser.add_argument("--target", choices=["B+", "L"], default="B+")
    parser.add_argument("--datasets", default="pumavos,vost")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.mode == "fit":
        run_fit()
    else:
        run_eval(args.target, [d.strip() for d in args.datasets.split(",") if d.strip()], args.limit)


if __name__ == "__main__":
    main()
