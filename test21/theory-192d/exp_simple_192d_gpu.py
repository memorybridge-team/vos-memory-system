#!/usr/bin/env python3
"""
초간단 GPU 실험: SAM 2.1 MemoryEncoder out_proj(256->64)에서 버려지는 192D 정보의 선형 전달 효과

데이터:
  - Fit  : LVOSv2 train 200개 영상의 첫 주석 프레임 (160 train + 40 val -> 최종 200 전체 적합, 819,200 토큰)
  - Test : PUMaVOS 전체 24개 영상 / 26개 객체 (완전 외부 집합, scene overlap = 0)

비교 대상 (모두 1x1 closed-form Ridge, Wx + b):
  0. direct          : source 64D maskmem 그대로 복사
  1. mem_64d         : source 64D maskmem -> target 64D maskmem (기존 단순 Wx+b)
  2. null_192d_only  : source out_proj가 버리는 순수 192D 영공간만 -> target 64D maskmem
  3. fuser_256d      : source Fuser 출력(64D + 버려지는 192D = 256D) -> target 64D maskmem
  4. pix_256d_memenc : source pix_feat(256D) -> target pix_feat(256D) -> target MemoryEncoder -> 64D

Part 1: 4모델(T, S, B+, L) 12개 유향 쌍 전체의 PUMaVOS Test R^2 / Cosine
Part 2: PUMaVOS 전체 26개 객체에서 최초 프레임(Conditioning memory)만 변환해 Large에 주입한 Live 추적 IoU
        (Small->Large 5종 + Tiny->Large 3종 + Large native 상한 = 총 9종을 백본 1회 통과로 동시 평가)
"""

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from sam2.build_sam import build_sam2_video_predictor

CKPT_DIR = Path("/workspace/j700qtcgrg/CMMT/checkpoints")
LVOS_TRAIN = Path("/workspace/j700qtcgrg/CMMT/data/LVOSv2/extracted/train")
PUMAVOS_ROOT = Path("/workspace/j700qtcgrg/CMMT/data/PUMaVOS/extracted/PUBLIC_PUMaVOS")
OUT_DIR = Path("/workspace/exp-simple-192d-20261211/results")
SYMLINK_ROOT = Path("/tmp/pumavos_numlinks_20261211")

MODELS = {
    "T": ("configs/sam2.1/sam2.1_hiera_t.yaml", CKPT_DIR / "sam2.1_hiera_tiny.pt"),
    "S": ("configs/sam2.1/sam2.1_hiera_s.yaml", CKPT_DIR / "sam2.1_hiera_small.pt"),
    "B+": ("configs/sam2.1/sam2.1_hiera_b+.yaml", CKPT_DIR / "sam2.1_hiera_base_plus.pt"),
    "L": ("configs/sam2.1/sam2.1_hiera_l.yaml", CKPT_DIR / "sam2.1_hiera_large.pt"),
}

N_FIT_VIDEOS = 200
N_TRAIN_VIDEOS = 160
ALPHAS = [0.0, 1e-6, 1e-4, 1e-2, 1e-1]

IMG_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMG_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def collect_lvos_fit_samples(n_videos: int):
    vids = sorted([d.name for d in (LVOS_TRAIN / "Annotations").iterdir() if d.is_dir()])
    idxs = np.linspace(0, len(vids) - 1, n_videos, dtype=int)
    samples = []
    for idx in idxs:
        v = vids[idx]
        ann_dir = LVOS_TRAIN / "Annotations" / v
        img_dir = LVOS_TRAIN / "JPEGImages" / v
        for ann_path in sorted(ann_dir.glob("*.png")):
            ann = np.array(Image.open(ann_path))
            ids = [int(x) for x in np.unique(ann) if x > 0]
            if ids:
                img_path = img_dir / (ann_path.stem + ".jpg")
                if img_path.exists():
                    samples.append((v, ids[0], img_path, ann_path))
                    break
    return samples


def collect_pumavos_test_samples():
    vids = sorted([d.name for d in (PUMAVOS_ROOT / "Annotations").iterdir() if d.is_dir()])
    samples = []
    for v in vids:
        ann_dir = PUMAVOS_ROOT / "Annotations" / v
        img_dir = PUMAVOS_ROOT / "JPEGImages" / v
        ann0 = sorted(ann_dir.glob("*.png"))[0]
        img0 = img_dir / (ann0.stem + ".jpg")
        a0 = np.array(Image.open(ann0))
        ids = [int(x) for x in np.unique(a0) if x > 0]
        for oid in ids:
            samples.append((v, oid, img0, ann0))
    return samples


def load_image_and_mask(img_path: Path, ann_path: Path, obj_id: int):
    img = Image.open(img_path).convert("RGB").resize((1024, 1024), Image.BILINEAR)
    img_t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    img_t = (img_t - IMG_MEAN) / IMG_STD

    ann = np.array(Image.open(ann_path))
    mask_bin = (ann == obj_id).astype(np.float32)
    mask_t = torch.from_numpy(mask_bin).unsqueeze(0).unsqueeze(0)
    mask_1024 = F.interpolate(mask_t, size=(1024, 1024), mode="nearest")
    return img_t, mask_1024, mask_bin


def compute_null_basis(out_proj_weight: torch.Tensor):
    """out_proj.weight [64, 256, 1, 1] -> V_row [256, 64], V_null [256, 192]."""
    W = out_proj_weight.detach().double().reshape(64, 256)
    _, _, Vh = torch.linalg.svd(W, full_matrices=True)
    return Vh[:64, :].T.contiguous().float(), Vh[64:, :].T.contiguous().float()


@torch.no_grad()
def extract_model_features(model_key: str, samples, device: torch.device):
    cfg, ckpt = MODELS[model_key]
    predictor = build_sam2_video_predictor(cfg, str(ckpt), device=device)
    predictor.eval()

    fuser_buf = {}

    def hook_fuser(module, inp, out):
        fuser_buf["out"] = out.detach()

    handle = predictor.memory_encoder.fuser.register_forward_hook(hook_fuser)

    pix_list, fuser_list, mem_list, ptr_list = [], [], [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _, oid, img_path, ann_path in samples:
            img_t, mask_1024, _ = load_image_and_mask(img_path, ann_path, oid)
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

            pix_list.append(pix_feat[0].permute(1, 2, 0).reshape(-1, 256).cpu().float())
            fuser_list.append(fuser_buf["out"][0].permute(1, 2, 0).reshape(-1, 256).cpu().float())
            mem_list.append(maskmem_feats[0].permute(1, 2, 0).reshape(-1, 64).cpu().float())
            ptr_list.append(obj_ptr[0].cpu().float())

    handle.remove()
    V_row, V_null = compute_null_basis(predictor.memory_encoder.out_proj.weight.cpu())
    data = {
        "pix": torch.stack(pix_list, dim=0),      # [N, 4096, 256]
        "fuser": torch.stack(fuser_list, dim=0),  # [N, 4096, 256]
        "mem": torch.stack(mem_list, dim=0),      # [N, 4096, 64]
        "ptr": torch.stack(ptr_list, dim=0),      # [N, 256]
        "V_row": V_row,
        "V_null": V_null,
    }
    return predictor, data


def fit_ridge_gpu(X: torch.Tensor, Y: torch.Tensor, alpha: float, device: torch.device):
    """FP64 closed-form centered Ridge on GPU (Gram accumulation in chunks for low VRAM)."""
    d_in = X.shape[1]
    d_out = Y.shape[1]
    n = X.shape[0]
    chunk = 65536
    sum_x = torch.zeros(d_in, dtype=torch.float64, device=device)
    sum_y = torch.zeros(d_out, dtype=torch.float64, device=device)
    xtx = torch.zeros((d_in, d_in), dtype=torch.float64, device=device)
    xty = torch.zeros((d_in, d_out), dtype=torch.float64, device=device)

    for s in range(0, n, chunk):
        xb = X[s:s + chunk].to(device, dtype=torch.float64)
        yb = Y[s:s + chunk].to(device, dtype=torch.float64)
        sum_x += xb.sum(dim=0)
        sum_y += yb.sum(dim=0)
        xtx += xb.T @ xb
        xty += xb.T @ yb

    mu_x = sum_x / n
    mu_y = sum_y / n
    G = xtx / n - torch.outer(mu_x, mu_x)
    C = xty / n - torch.outer(mu_x, mu_y)

    lam = alpha * (torch.trace(G).item() / d_in)
    if lam == 0.0:
        W = torch.linalg.pinv(G, rcond=1e-10) @ C
    else:
        G_reg = G + lam * torch.eye(d_in, dtype=torch.float64, device=device)
        W = torch.linalg.solve(G_reg, C)
    b = mu_y - mu_x @ W
    return W.cpu().float(), b.cpu().float()


def eval_metrics(Y_pred: torch.Tensor, Y_true: torch.Tensor):
    diff = (Y_pred - Y_true).double()
    sse = diff.square().sum().item()
    yt = Y_true.double()
    sst = (yt - yt.mean(dim=0, keepdim=True)).square().sum().item()
    r2 = 1.0 - sse / sst
    mse = sse / Y_true.numel()
    cos = F.cosine_similarity(Y_pred.double(), yt, dim=-1).mean().item()
    return {"r2": r2, "mse": mse, "cos": cos}


def fit_best_ridge(X_tr, Y_tr, X_va, Y_va, device):
    best_a, best_mse = ALPHAS[0], float("inf")
    for a in ALPHAS:
        W, b = fit_ridge_gpu(X_tr, Y_tr, a, device)
        m = eval_metrics(X_va @ W + b, Y_va)
        if m["mse"] < best_mse:
            best_mse = m["mse"]
            best_a = a
    X_all = torch.cat([X_tr, X_va], dim=0)
    Y_all = torch.cat([Y_tr, Y_va], dim=0)
    W, b = fit_ridge_gpu(X_all, Y_all, best_a, device)
    return W, b, best_a


@torch.no_grad()
def run_pixfeat_through_target_memenc(predictor, pix_hat_3d, samples, device):
    out_mems = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, (_, oid, img_path, ann_path) in enumerate(samples):
            _, mask_1024, _ = load_image_and_mask(img_path, ann_path, oid)
            mask_1024 = mask_1024.to(device)
            high_res_masks = mask_1024.float() * 20.0 - 10.0
            mask_for_mem = torch.sigmoid(high_res_masks) * 20.0 - 10.0
            pix_feat = pix_hat_3d[i].reshape(64, 64, 256).permute(2, 0, 1).unsqueeze(0).to(device)
            mem_out = predictor.memory_encoder(pix_feat, mask_for_mem, skip_mask_sigmoid=True)
            mem = mem_out["vision_features"][0].permute(1, 2, 0).reshape(-1, 64).cpu().float()
            out_mems.append(mem)
    return torch.stack(out_mems, dim=0)


def ensure_numeric_symlinks(video: str) -> Path:
    src_dir = PUMAVOS_ROOT / "JPEGImages" / video
    dst_dir = SYMLINK_ROOT / video
    if dst_dir.exists():
        return dst_dir
    dst_dir.mkdir(parents=True, exist_ok=True)
    for i, jpg in enumerate(sorted(src_dir.glob("*.jpg"))):
        link = dst_dir / f"{i:06d}.jpg"
        if not link.exists():
            os.symlink(jpg, link)
    return dst_dir


@torch.no_grad()
def evaluate_live_video_object(
    target_predictor,
    video: str,
    gt_obj_id: int,
    variants: dict,  # name -> (cond_mem [1,64,64,64] or None, cond_ptr [1,256] or None)
    device: torch.device,
):
    """
    한 (video, gt_obj_id)에 대해 모든 variant를 독립 obj_id로 묶어
    Large 이미지 백본을 프레임당 딱 1번만 실행하며 전체 프레임 IoU(J) 측정.
    """
    link_dir = ensure_numeric_symlinks(video)
    ann_paths = sorted((PUMAVOS_ROOT / "Annotations" / video).glob("*.png"))
    gt0 = (np.array(Image.open(ann_paths[0])) == gt_obj_id)

    variant_names = list(variants.keys())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = target_predictor.init_state(
            video_path=str(link_dir),
            offload_video_to_cpu=True,
            async_loading_frames=False,
        )
        for vid_idx, vname in enumerate(variant_names, start=1):
            target_predictor.add_new_mask(
                inference_state=state,
                frame_idx=0,
                obj_id=vid_idx,
                mask=gt0,
            )
        target_predictor.propagate_in_video_preflight(state)

        # 각 variant의 frame 0 conditioning memory 교체 (None이면 Large native 유지)
        for obj_idx, vname in enumerate(variant_names):
            cond_mem, cond_ptr = variants[vname]
            if cond_mem is not None:
                cond_out = state["output_dict_per_obj"][obj_idx]["cond_frame_outputs"][0]
                cond_out["maskmem_features"] = cond_mem.to(
                    device=cond_out["maskmem_features"].device,
                    dtype=cond_out["maskmem_features"].dtype,
                )
                if cond_ptr is not None:
                    cond_out["obj_ptr"] = cond_ptr.to(
                        device=cond_out["obj_ptr"].device,
                        dtype=cond_out["obj_ptr"].dtype,
                    )

        # 프레임 0..끝 추적 (fidx=0은 preflight conditioning 출력이므로 fidx>=1부터 채점)
        per_var_ious = {vname: [] for vname in variant_names}  # list of (fidx, iou)
        for fidx, obj_ids, mask_logits in target_predictor.propagate_in_video(state):
            if fidx == 0:
                continue
            gt_np = (np.array(Image.open(ann_paths[fidx])) == gt_obj_id)
            if not gt_np.any():
                continue
            gt_t = torch.from_numpy(gt_np).to(mask_logits.device)
            preds = (mask_logits[:, 0] > 0.0)  # [K, H, W]
            inter = (preds & gt_t.unsqueeze(0)).sum(dim=(1, 2)).float()
            union = (preds | gt_t.unsqueeze(0)).sum(dim=(1, 2)).float()
            ious = (inter / union.clamp_min(1.0)).cpu().tolist()
            for vname, iou_val in zip(variant_names, ious):
                per_var_ious[vname].append((fidx, iou_val * 100.0))

        target_predictor.reset_state(state)

    # 시간 창별 집계
    out = {}
    for vname, pairs in per_var_ious.items():
        vals_all = [x for _, x in pairs]
        w_f1 = [x for f, x in pairs if f == 1]
        w_1_6 = [x for f, x in pairs if 1 <= f <= 6]
        w_7_16 = [x for f, x in pairs if 7 <= f <= 16]
        w_17_100 = [x for f, x in pairs if 17 <= f <= 100]
        w_101 = [x for f, x in pairs if f >= 101]
        out[vname] = {
            "f1": float(np.mean(w_f1)) if w_f1 else None,
            "w1_6": float(np.mean(w_1_6)) if w_1_6 else None,
            "w7_16": float(np.mean(w_7_16)) if w_7_16 else None,
            "w17_100": float(np.mean(w_17_100)) if w_17_100 else None,
            "w101p": float(np.mean(w_101)) if w_101 else None,
            "all": float(np.mean(vals_all)) if vals_all else None,
            "n_vis_frames": len(vals_all),
        }
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(device)}", flush=True)

    fit_samples = collect_lvos_fit_samples(N_FIT_VIDEOS)
    test_samples = collect_pumavos_test_samples()
    all_samples = fit_samples + test_samples
    n_fit = len(fit_samples)
    n_tr = N_TRAIN_VIDEOS
    print(f"Samples: LVOS fit={n_fit} (train={n_tr}, val={n_fit - n_tr}), PUMaVOS test={len(test_samples)} objects", flush=True)

    # 1. 4모델 특징 추출
    feats = {}
    L_pred = None
    for m in ["T", "S", "B+", "L"]:
        tm = time.time()
        pred, data = extract_model_features(m, all_samples, device)
        feats[m] = data
        if m == "L":
            L_pred = pred
        else:
            del pred
            torch.cuda.empty_cache()
        print(f"  Extracted {m} ({len(all_samples)} frames): {time.time() - tm:.1f}s", flush=True)

    # 2. Part 1: 12쌍 전체 Unseen PUMaVOS Test R^2 / Cosine
    pair_results = {}
    saved_maps = {}
    model_order = ["T", "S", "B+", "L"]

    print("\n=== Part 1: 12개 유향 쌍 PUMaVOS Unseen Test R^2 (26객체 = 106,496 토큰) ===", flush=True)
    header = f"{'Pair':<8} | {'Direct':>8} | {'64D':>8} | {'Null192':>8} | {'Fuser256':>8} | {'Δ(256-64)':>9} | {'Pix256->ME':>10}"
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for src in model_order:
        V_null = feats[src]["V_null"]
        X_mem_all = feats[src]["mem"]
        X_fuser_all = feats[src]["fuser"]
        X_null_all = torch.matmul(X_fuser_all, V_null)
        X_pix_all = feats[src]["pix"]

        for tgt in model_order:
            if src == tgt:
                continue
            pair = f"{src}->{tgt}"
            Y_mem_all = feats[tgt]["mem"]
            Y_pix_all = feats[tgt]["pix"]

            def split_flat(T):
                return (
                    T[:n_tr].reshape(-1, T.shape[-1]),
                    T[n_tr:n_fit].reshape(-1, T.shape[-1]),
                    T[n_fit:].reshape(-1, T.shape[-1]),
                )

            Xm_tr, Xm_va, Xm_te = split_flat(X_mem_all)
            Xn_tr, Xn_va, Xn_te = split_flat(X_null_all)
            Xf_tr, Xf_va, Xf_te = split_flat(X_fuser_all)
            Xp_tr, Xp_va, Xp_te = split_flat(X_pix_all)
            Ym_tr, Ym_va, Ym_te = split_flat(Y_mem_all)
            Yp_tr, Yp_va, Yp_te = split_flat(Y_pix_all)

            m_direct = eval_metrics(Xm_te, Ym_te)

            Wm, bm, am = fit_best_ridge(Xm_tr, Ym_tr, Xm_va, Ym_va, device)
            m_64 = eval_metrics(Xm_te @ Wm + bm, Ym_te)

            Wn, bn, an = fit_best_ridge(Xn_tr, Ym_tr, Xn_va, Ym_va, device)
            m_null = eval_metrics(Xn_te @ Wn + bn, Ym_te)

            Wf, bf, af = fit_best_ridge(Xf_tr, Ym_tr, Xf_va, Ym_va, device)
            m_fuser = eval_metrics(Xf_te @ Wf + bf, Ym_te)

            m_pix_me = None
            if tgt == "L":
                Wp, bp, ap = fit_best_ridge(Xp_tr, Yp_tr, Xp_va, Yp_va, device)
                pix_te_hat = (Xp_te @ Wp + bp).reshape(len(test_samples), 4096, 256)
                mem_from_pix = run_pixfeat_through_target_memenc(
                    L_pred, pix_te_hat, test_samples, device
                ).reshape(-1, 64)
                m_pix_me = eval_metrics(mem_from_pix, Ym_te)

                Wptr, bptr, _ = fit_best_ridge(
                    feats[src]["ptr"][:n_tr],
                    feats[tgt]["ptr"][:n_tr],
                    feats[src]["ptr"][n_tr:n_fit],
                    feats[tgt]["ptr"][n_tr:n_fit],
                    device,
                )
                saved_maps[pair] = {
                    "W_mem": Wm, "b_mem": bm,
                    "W_fuser": Wf, "b_fuser": bf,
                    "W_null": Wn, "b_null": bn,
                    "W_pix": Wp, "b_pix": bp,
                    "W_ptr": Wptr, "b_ptr": bptr,
                }

            delta = m_fuser["r2"] - m_64["r2"]
            pix_str = f"{m_pix_me['r2']:10.4f}" if m_pix_me is not None else f"{'—':>10}"
            print(
                f"{pair:<8} | {m_direct['r2']:8.4f} | {m_64['r2']:8.4f} | "
                f"{m_null['r2']:8.4f} | {m_fuser['r2']:8.4f} | {delta:+9.4f} | {pix_str}",
                flush=True,
            )

            pair_results[pair] = {
                "direct": m_direct,
                "mem_64d": {**m_64, "alpha": am},
                "null_192d_only": {**m_null, "alpha": an},
                "fuser_256d": {**m_fuser, "alpha": af},
                "delta_fuser_minus_64d_r2": delta,
                "pix_256d_via_target_memenc": m_pix_me,
            }

    # 중간 저장 (Part 1)
    (OUT_DIR / "part1_offline.json").write_text(json.dumps(pair_results, indent=2))

    # 3. Part 2: PUMaVOS 26개 객체 전체 Live 추적 (Small->Large + Tiny->Large 동시 1-pass 평가!)
    print("\n=== Part 2: PUMaVOS 26객체 Live 추적 (최초 프레임만 변환 -> Large 주입, 평균 IoU %) ===", flush=True)
    variant_keys = [
        "L_native",
        "S2L_direct",
        "S2L_mem_64d",
        "S2L_null_192d",
        "S2L_fuser_256d",
        "S2L_pix_256d_me",
        "T2L_mem_64d",
        "T2L_fuser_256d",
        "T2L_pix_256d_me",
    ]
    per_case = {}

    for ti, (v, oid, img0, ann0) in enumerate(test_samples):
        tv = time.time()
        sidx = n_fit + ti
        variants = {"L_native": (None, None)}

        # Small -> Large
        mpS = saved_maps["S->L"]
        ptrS_hat = feats["S"]["ptr"][sidx:sidx + 1] @ mpS["W_ptr"] + mpS["b_ptr"]
        variants["S2L_direct"] = (
            feats["S"]["mem"][sidx].reshape(64, 64, 64).permute(2, 0, 1).unsqueeze(0),
            feats["S"]["ptr"][sidx:sidx + 1],
        )
        variants["S2L_mem_64d"] = (
            (feats["S"]["mem"][sidx] @ mpS["W_mem"] + mpS["b_mem"]).reshape(64, 64, 64).permute(2, 0, 1).unsqueeze(0),
            ptrS_hat,
        )
        variants["S2L_null_192d"] = (
            ((feats["S"]["fuser"][sidx] @ feats["S"]["V_null"]) @ mpS["W_null"] + mpS["b_null"]).reshape(64, 64, 64).permute(2, 0, 1).unsqueeze(0),
            ptrS_hat,
        )
        variants["S2L_fuser_256d"] = (
            (feats["S"]["fuser"][sidx] @ mpS["W_fuser"] + mpS["b_fuser"]).reshape(64, 64, 64).permute(2, 0, 1).unsqueeze(0),
            ptrS_hat,
        )
        pixS_hat = feats["S"]["pix"][sidx] @ mpS["W_pix"] + mpS["b_pix"]
        memS_pix = run_pixfeat_through_target_memenc(L_pred, pixS_hat.unsqueeze(0), [(v, oid, img0, ann0)], device)[0]
        variants["S2L_pix_256d_me"] = (
            memS_pix.reshape(64, 64, 64).permute(2, 0, 1).unsqueeze(0),
            ptrS_hat,
        )

        # Tiny -> Large
        mpT = saved_maps["T->L"]
        ptrT_hat = feats["T"]["ptr"][sidx:sidx + 1] @ mpT["W_ptr"] + mpT["b_ptr"]
        variants["T2L_mem_64d"] = (
            (feats["T"]["mem"][sidx] @ mpT["W_mem"] + mpT["b_mem"]).reshape(64, 64, 64).permute(2, 0, 1).unsqueeze(0),
            ptrT_hat,
        )
        variants["T2L_fuser_256d"] = (
            (feats["T"]["fuser"][sidx] @ mpT["W_fuser"] + mpT["b_fuser"]).reshape(64, 64, 64).permute(2, 0, 1).unsqueeze(0),
            ptrT_hat,
        )
        pixT_hat = feats["T"]["pix"][sidx] @ mpT["W_pix"] + mpT["b_pix"]
        memT_pix = run_pixfeat_through_target_memenc(L_pred, pixT_hat.unsqueeze(0), [(v, oid, img0, ann0)], device)[0]
        variants["T2L_pix_256d_me"] = (
            memT_pix.reshape(64, 64, 64).permute(2, 0, 1).unsqueeze(0),
            ptrT_hat,
        )

        case_key = f"{v}:obj{oid}"
        res = evaluate_live_video_object(L_pred, v, oid, variants, device)
        per_case[case_key] = res
        print(
            f"  [{ti+1:02d}/{len(test_samples)}] {case_key:<18} ({time.time()-tv:4.1f}s) | "
            f"L={res['L_native']['all']:5.1f} | S2L: 64D={res['S2L_mem_64d']['all']:5.1f}, "
            f"N192={res['S2L_null_192d']['all']:5.1f}, F256={res['S2L_fuser_256d']['all']:5.1f}, "
            f"Pix256={res['S2L_pix_256d_me']['all']:5.1f}",
            flush=True,
        )

    # 전체 집계
    print("\n=== Part 2 최종 요약 (PUMaVOS 26객체 평균 IoU %, 무너짐 = L_native 대비 -20 미만) ===", flush=True)
    agg = {}
    hdr = f"{'Method':<18} | {'+1':>6} | {'+1..6':>6} | {'+7..16':>6} | {'+17..100':>8} | {'+101..':>6} | {'All':>6} | {'Δ vs L':>7} | {'Collapse':>8}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    for vk in variant_keys:
        row = {}
        for wk in ["f1", "w1_6", "w7_16", "w17_100", "w101p", "all"]:
            vals = [per_case[ck][vk][wk] for ck in per_case if per_case[ck][vk][wk] is not None]
            row[wk] = float(np.mean(vals)) if vals else None
        deltas = [per_case[ck][vk]["all"] - per_case[ck]["L_native"]["all"] for ck in per_case]
        row["delta_vs_L"] = float(np.mean(deltas))
        row["collapse_lt_m20"] = int(sum(d < -20.0 for d in deltas))
        agg[vk] = row
        print(
            f"{vk:<18} | {row['f1']:6.2f} | {row['w1_6']:6.2f} | {row['w7_16']:6.2f} | "
            f"{row['w17_100']:8.2f} | {row['w101p']:6.2f} | {row['all']:6.2f} | "
            f"{row['delta_vs_L']:+7.2f} | {row['collapse_lt_m20']:>2d}/26",
            flush=True,
        )

    full = {
        "device": torch.cuda.get_device_name(device),
        "elapsed_sec": round(time.time() - t0, 2),
        "n_fit_lvos": n_fit,
        "n_test_pumavos_objects": len(test_samples),
        "part1_offline_r2": pair_results,
        "part2_live_summary": agg,
        "part2_live_per_case": per_case,
    }
    out_json = OUT_DIR / "results_full.json"
    out_json.write_text(json.dumps(full, indent=2))
    print(f"\nDONE in {full['elapsed_sec']}s -> {out_json}", flush=True)

    # 임시 심볼릭 링크 정리
    if SYMLINK_ROOT.exists():
        shutil.rmtree(SYMLINK_ROOT, ignore_errors=True)


if __name__ == "__main__":
    main()
