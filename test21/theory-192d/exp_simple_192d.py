#!/usr/bin/env python3
"""
초간단 실험: SAM 2.1 MemoryEncoder out_proj(256->64)에서 버려지는 192D 정보의 선형 전달 효과 검증

비교 대상 (모두 1x1 closed-form Ridge, Wx + b):
  0. Direct Copy       : source 64D maskmem 그대로 복사
  1. 64D -> 64D        : source 64D maskmem -> target 64D maskmem
  2. Null-192D -> 64D  : source out_proj 영공간(버려지는 순수 192D)만 -> target 64D maskmem
  3. Fuser-256D -> 64D : source Fuser 출력(64D + 버려지는 192D = 256D) -> target 64D maskmem
  4. PixFeat-256D -> T : source pix_feat(256D) -> target pix_feat(256D) -> target MemoryEncoder -> 64D

1부: 4모델(Tiny, Small, Base+, Large) 12개 유향 쌍 전체의 Unseen Test R^2 / Cosine 측정
2부: Unseen DAVIS 테스트 영상 3편에서 최초 프레임(Conditioning memory) 변환 후 Large Live 추적 J&F 비교
"""

import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from sam2.build_sam import build_sam2_video_predictor

ROOT = Path("/Users/rokpolar/Documents/종프2")
DAVIS_IMG = ROOT / "sam2/data/DAVIS/JPEGImages/480p"
DAVIS_ANN = ROOT / "sam2/data/DAVIS/Annotations/480p"
CKPT_DIR = ROOT / "sam2/checkpoints"
OUT_DIR = ROOT / "07_선형변환_이론연구/results_simple_192d"

MODELS = {
    "T": ("configs/sam2.1/sam2.1_hiera_t.yaml", CKPT_DIR / "sam2.1_hiera_tiny.pt"),
    "S": ("configs/sam2.1/sam2.1_hiera_s.yaml", CKPT_DIR / "sam2.1_hiera_small.pt"),
    "B+": ("configs/sam2.1/sam2.1_hiera_b+.yaml", CKPT_DIR / "sam2.1_hiera_base_plus.pt"),
    "L": ("configs/sam2.1/sam2.1_hiera_l.yaml", CKPT_DIR / "sam2.1_hiera_large.pt"),
}

FIT_VIDEOS = [
    "blackswan",
    "bmx-bumps",
    "bmx-trees",
    "boat",
    "boxing-fisheye",
    "breakdance",
    "breakdance-flare",
]
TEST_VIDEOS = ["bus", "camel", "motocross-jump"]

FRAMES_PER_VIDEO = 5
ALPHAS = [0.0, 1e-6, 1e-4, 1e-2, 1e-1]

IMG_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMG_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_frame_and_mask(video: str, frame_idx: int, obj_id: int = 1):
    img_path = DAVIS_IMG / video / f"{frame_idx:05d}.jpg"
    ann_path = DAVIS_ANN / video / f"{frame_idx:05d}.png"
    img = Image.open(img_path).convert("RGB").resize((1024, 1024), Image.BILINEAR)
    img_t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    img_t = (img_t - IMG_MEAN) / IMG_STD

    ann = np.array(Image.open(ann_path))
    mask_bin = (ann == obj_id).astype(np.float32)
    mask_t = torch.from_numpy(mask_bin).unsqueeze(0).unsqueeze(0)
    mask_1024 = F.interpolate(mask_t, size=(1024, 1024), mode="nearest")
    return img_t, mask_1024, mask_bin


def sample_frame_indices(video: str, n: int):
    ann_files = sorted((DAVIS_ANN / video).glob("*.png"))
    total = len(ann_files)
    idxs = np.linspace(0, total - 1, n, dtype=int).tolist()
    return idxs


def compute_null_basis(out_proj_weight: torch.Tensor):
    """out_proj.weight: [64, 256, 1, 1] -> 직교 기저 V_row [256, 64], V_null [256, 192]."""
    W = out_proj_weight.detach().double().reshape(64, 256)
    _, _, Vh = torch.linalg.svd(W, full_matrices=True)
    V_row = Vh[:64, :].T.contiguous()    # [256, 64]
    V_null = Vh[64:, :].T.contiguous()   # [256, 192]
    return V_row.float(), V_null.float()


@torch.no_grad()
def extract_model_features(model_key: str, samples, device: torch.device):
    """한 모델로 모든 샘플의 (pix_feat 256D, fuser_out 256D, maskmem 64D) 추출."""
    cfg, ckpt = MODELS[model_key]
    predictor = build_sam2_video_predictor(cfg, str(ckpt), device=device)
    predictor.eval()

    fuser_buf = {}

    def hook_fuser(module, inp, out):
        fuser_buf["out"] = out.detach()

    handle = predictor.memory_encoder.fuser.register_forward_hook(hook_fuser)

    pix_list, fuser_list, mem_list, ptr_list = [], [], [], []
    for video, fidx in samples:
        img_t, mask_1024, _ = load_frame_and_mask(video, fidx)
        img_t = img_t.to(device)
        mask_1024 = mask_1024.to(device)

        backbone_out = predictor.forward_image(img_t)
        _, vision_feats, _, feat_sizes = predictor._prepare_backbone_features(backbone_out)

        H, W = feat_sizes[-1]
        pix_feat = vision_feats[-1].permute(1, 2, 0).view(1, predictor.hidden_dim, H, W)
        high_res = [
            x.permute(1, 2, 0).view(x.size(1), x.size(2), *s)
            for x, s in zip(vision_feats[:-1], feat_sizes[:-1])
        ]
        # 공식 _use_mask_as_output 경로와 동일하게 GT 마스크 로짓 생성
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

        # [1, C, 64, 64] -> [4096, C] (float32, CPU)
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


def fit_ridge(X: torch.Tensor, Y: torch.Tensor, alpha: float):
    """FP64 closed-form centered Ridge: Y_hat = X @ W + b."""
    Xd = X.double()
    Yd = Y.double()
    mu_x = Xd.mean(dim=0, keepdim=True)
    mu_y = Yd.mean(dim=0, keepdim=True)
    Xc = Xd - mu_x
    Yc = Yd - mu_y
    n, d = Xc.shape
    G = (Xc.T @ Xc) / n
    C = (Xc.T @ Yc) / n
    lam = alpha * (torch.trace(G).item() / d)
    if lam == 0.0:
        W = torch.linalg.pinv(G, rcond=1e-10) @ C
    else:
        G_reg = G + lam * torch.eye(d, dtype=torch.float64)
        W = torch.linalg.solve(G_reg, C)
    b = (mu_y - mu_x @ W).squeeze(0)
    return W.float(), b.float()


def eval_metrics(Y_pred: torch.Tensor, Y_true: torch.Tensor):
    diff = (Y_pred - Y_true).double()
    sse = diff.square().sum().item()
    yt = Y_true.double()
    sst = (yt - yt.mean(dim=0, keepdim=True)).square().sum().item()
    r2 = 1.0 - sse / sst
    mse = sse / Y_true.numel()
    cos = F.cosine_similarity(Y_pred.double(), yt, dim=-1).mean().item()
    return {"r2": r2, "mse": mse, "cos": cos}


def fit_best_ridge(X_fit, Y_fit, X_val, Y_val):
    """내부 validation(fit의 마지막 2영상)으로 alpha만 고르고, 전체 fit으로 최종 적합."""
    best_a, best_mse = ALPHAS[0], float("inf")
    for a in ALPHAS:
        W, b = fit_ridge(X_fit, Y_fit, a)
        m = eval_metrics(X_val @ W + b, Y_val)
        if m["mse"] < best_mse:
            best_mse = m["mse"]
            best_a = a
    X_all = torch.cat([X_fit, X_val], dim=0)
    Y_all = torch.cat([Y_fit, Y_val], dim=0)
    W, b = fit_ridge(X_all, Y_all, best_a)
    return W, b, best_a


@torch.no_grad()
def run_pixfeat_through_target_memenc(predictor, pix_hat_flat, samples, device):
    """변환된 256D pix_feat를 타겟 MemoryEncoder에 통과시켜 64D maskmem 생성."""
    out_mems = []
    for i, (video, fidx) in enumerate(samples):
        _, mask_1024, _ = load_frame_and_mask(video, fidx)
        mask_1024 = mask_1024.to(device)
        # _use_mask_as_output의 high_res_masks와 동일하게 -10/+10 로짓 생성
        high_res_masks = mask_1024.float() * 20.0 - 10.0
        mask_for_mem = torch.sigmoid(high_res_masks) * 20.0 - 10.0
        pix_feat = pix_hat_flat[i].reshape(64, 64, 256).permute(2, 0, 1).unsqueeze(0).to(device)
        mem_out = predictor.memory_encoder(pix_feat, mask_for_mem, skip_mask_sigmoid=True)
        mem = mem_out["vision_features"][0].permute(1, 2, 0).reshape(-1, 64).cpu().float()
        out_mems.append(mem)
    return torch.stack(out_mems, dim=0)


def compute_mask_iou(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    inter = np.logical_and(pred_bin, gt_bin).sum()
    union = np.logical_or(pred_bin, gt_bin).sum()
    if union == 0:
        return 1.0
    return float(inter / union)


@torch.no_grad()
def evaluate_live_cond_injection(
    target_predictor,
    video: str,
    cond_mem_64: torch.Tensor,   # [1, 64, 64, 64] or None for native
    cond_ptr_256: torch.Tensor,  # [1, 256] or None for native
    device: torch.device,
):
    """
    테스트 영상의 frame 0 conditioning memory를 주어진 텐서로 교체(또는 원본 유지)한 뒤,
    frame 1 ~ 끝까지 Large로 추적하여 frame 1 IoU와 전체 평균 IoU(J)를 측정.
    """
    video_dir = str(DAVIS_IMG / video)
    state = target_predictor.init_state(video_path=video_dir)
    _, _, gt0 = load_frame_and_mask(video, 0, obj_id=1)
    target_predictor.add_new_mask(
        inference_state=state,
        frame_idx=0,
        obj_id=1,
        mask=gt0.astype(bool),
    )
    target_predictor.propagate_in_video_preflight(state)

    if cond_mem_64 is not None:
        cond_out = state["output_dict_per_obj"][0]["cond_frame_outputs"][0]
        cond_out["maskmem_features"] = cond_mem_64.to(
            device=cond_out["maskmem_features"].device,
            dtype=cond_out["maskmem_features"].dtype,
        )
        if cond_ptr_256 is not None:
            cond_out["obj_ptr"] = cond_ptr_256.to(
                device=cond_out["obj_ptr"].device,
                dtype=cond_out["obj_ptr"].dtype,
            )

    ious = []
    for fidx, obj_ids, mask_logits in target_predictor.propagate_in_video(state, start_frame_idx=1):
        pred_bin = (mask_logits[0, 0] > 0.0).cpu().numpy()
        ann_path = DAVIS_ANN / video / f"{fidx:05d}.png"
        gt_bin = (np.array(Image.open(ann_path)) == 1)
        ious.append(compute_mask_iou(pred_bin, gt_bin))

    target_predictor.reset_state(state)
    return {
        "frame1_iou": ious[0] * 100.0,
        "early_1_6_iou": float(np.mean(ious[:6])) * 100.0,
        "late_17_end_iou": float(np.mean(ious[16:])) * 100.0 if len(ious) > 16 else float(np.mean(ious)) * 100.0,
        "all_iou": float(np.mean(ious)) * 100.0,
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"Device: {device}")

    fit_samples = [(v, f) for v in FIT_VIDEOS for f in sample_frame_indices(v, FRAMES_PER_VIDEO)]
    test_samples = [(v, f) for v in TEST_VIDEOS for f in sample_frame_indices(v, FRAMES_PER_VIDEO)]
    all_samples = fit_samples + test_samples
    n_fit = len(fit_samples)          # 35 frames (first 25 train, last 10 internal val for alpha)
    n_train = 5 * FRAMES_PER_VIDEO    # 5 videos (25 frames)
    n_val = 2 * FRAMES_PER_VIDEO      # 2 videos (10 frames)
    print(f"Samples: fit={n_fit} frames (train={n_train}, val={n_val}), test={len(test_samples)} frames")

    # 1. 4개 모델에서 특징 추출
    feats = {}
    predictors = {}
    for m in ["T", "S", "B+", "L"]:
        tm = time.time()
        pred, data = extract_model_features(m, all_samples, device)
        feats[m] = data
        if m == "L":
            predictors[m] = pred
        else:
            del pred
            if device.type == "mps":
                torch.mps.empty_cache()
        print(f"  Extracted {m}: {time.time() - tm:.1f}s")

    # 2. 12개 유향 쌍 전체 오프라인 선형성 비교 (Test 3개 unseen 영상, 15프레임 = 61,440 토큰)
    pair_results = {}
    saved_maps = {}
    model_order = ["T", "S", "B+", "L"]

    print("\n=== Part 1: 12개 유향 쌍 Unseen Test R^2 (61,440 토큰) ===")
    header = f"{'Pair':<8} | {'Direct':>8} | {'64D':>8} | {'Null192':>8} | {'Fuser256':>8} | {'Δ(256-64)':>9} | {'Pix256->ME':>10}"
    print(header)
    print("-" * len(header))

    for src in model_order:
        V_null = feats[src]["V_null"]  # [256, 192]
        X_mem_all = feats[src]["mem"]        # [50, 4096, 64]
        X_fuser_all = feats[src]["fuser"]    # [50, 4096, 256]
        X_null_all = torch.matmul(X_fuser_all, V_null)  # [50, 4096, 192]
        X_pix_all = feats[src]["pix"]        # [50, 4096, 256]

        for tgt in model_order:
            if src == tgt:
                continue
            pair = f"{src}->{tgt}"
            Y_mem_all = feats[tgt]["mem"]
            Y_pix_all = feats[tgt]["pix"]

            def split_flat(T):
                return (
                    T[:n_train].reshape(-1, T.shape[-1]),
                    T[n_train:n_fit].reshape(-1, T.shape[-1]),
                    T[n_fit:].reshape(-1, T.shape[-1]),
                )

            Xm_tr, Xm_va, Xm_te = split_flat(X_mem_all)
            Xn_tr, Xn_va, Xn_te = split_flat(X_null_all)
            Xf_tr, Xf_va, Xf_te = split_flat(X_fuser_all)
            Xp_tr, Xp_va, Xp_te = split_flat(X_pix_all)
            Ym_tr, Ym_va, Ym_te = split_flat(Y_mem_all)
            Yp_tr, Yp_va, Yp_te = split_flat(Y_pix_all)

            m_direct = eval_metrics(Xm_te, Ym_te)

            Wm, bm, am = fit_best_ridge(Xm_tr, Ym_tr, Xm_va, Ym_va)
            m_64 = eval_metrics(Xm_te @ Wm + bm, Ym_te)

            Wn, bn, an = fit_best_ridge(Xn_tr, Ym_tr, Xn_va, Ym_va)
            m_null = eval_metrics(Xn_te @ Wn + bn, Ym_te)

            Wf, bf, af = fit_best_ridge(Xf_tr, Ym_tr, Xf_va, Ym_va)
            m_fuser = eval_metrics(Xf_te @ Wf + bf, Ym_te)

            # PixFeat 256 -> Target MemoryEncoder (타겟이 L일 때 실측)
            m_pix_me = None
            Wp, bp = None, None
            if tgt == "L":
                Wp, bp, ap = fit_best_ridge(Xp_tr, Yp_tr, Xp_va, Yp_va)
                pix_te_hat = (Xp_te @ Wp + bp).reshape(len(test_samples), 4096, 256)
                mem_from_pix = run_pixfeat_through_target_memenc(
                    predictors["L"], pix_te_hat, test_samples, device
                ).reshape(-1, 64)
                m_pix_me = eval_metrics(mem_from_pix, Ym_te)

                # Pointer map도 적합 (live 주입용)
                Wptr, bptr, _ = fit_best_ridge(
                    feats[src]["ptr"][:n_train],
                    feats[tgt]["ptr"][:n_train],
                    feats[src]["ptr"][n_train:n_fit],
                    feats[tgt]["ptr"][n_train:n_fit],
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
                f"{m_null['r2']:8.4f} | {m_fuser['r2']:8.4f} | {delta:+9.4f} | {pix_str}"
            )

            pair_results[pair] = {
                "direct": m_direct,
                "mem_64d": {**m_64, "alpha": am},
                "null_192d_only": {**m_null, "alpha": an},
                "fuser_256d": {**m_fuser, "alpha": af},
                "delta_fuser_minus_64d_r2": delta,
                "pix_256d_via_target_memenc": m_pix_me,
            }

    # 3. Part 2: Unseen DAVIS 테스트 영상 3편에서 최초 프레임(Conditioning) 주입 Live 추적 (T->L, S->L, B+->L)
    print("\n=== Part 2: Unseen Test 3영상 Live 추적 (최초 프레임 메모리 변환 -> Large 주입, 평균 IoU %) ===")
    live_results = {}
    L_pred = predictors["L"]

    # Large 단독 기준선
    native_scores = {}
    for v in TEST_VIDEOS:
        native_scores[v] = evaluate_live_cond_injection(L_pred, v, None, None, device)
    live_results["L_native"] = {
        "per_video": native_scores,
        "mean": {k: float(np.mean([native_scores[v][k] for v in TEST_VIDEOS])) for k in native_scores[TEST_VIDEOS[0]]},
    }
    mn = live_results["L_native"]["mean"]
    print(f"L native (상한)     | f1: {mn['frame1_iou']:5.2f} | 1-6: {mn['early_1_6_iou']:5.2f} | 17+: {mn['late_17_end_iou']:5.2f} | All: {mn['all_iou']:5.2f}")

    for src in ["T", "S", "B+"]:
        pair = f"{src}->L"
        mp = saved_maps[pair]
        live_results[pair] = {}
        for method in ["direct", "mem_64d", "null_192d_only", "fuser_256d", "pix_256d_memenc"]:
            per_v = {}
            for vi, v in enumerate(TEST_VIDEOS):
                sample_idx = n_fit + vi * FRAMES_PER_VIDEO  # frame 0 of each test video
                ptr_hat = (feats[src]["ptr"][sample_idx:sample_idx + 1] @ mp["W_ptr"] + mp["b_ptr"])

                if method == "direct":
                    mem_flat = feats[src]["mem"][sample_idx]
                    ptr_use = feats[src]["ptr"][sample_idx:sample_idx + 1]
                elif method == "mem_64d":
                    mem_flat = feats[src]["mem"][sample_idx] @ mp["W_mem"] + mp["b_mem"]
                    ptr_use = ptr_hat
                elif method == "null_192d_only":
                    x_null = feats[src]["fuser"][sample_idx] @ feats[src]["V_null"]
                    mem_flat = x_null @ mp["W_null"] + mp["b_null"]
                    ptr_use = ptr_hat
                elif method == "fuser_256d":
                    mem_flat = feats[src]["fuser"][sample_idx] @ mp["W_fuser"] + mp["b_fuser"]
                    ptr_use = ptr_hat
                elif method == "pix_256d_memenc":
                    pix_hat = feats[src]["pix"][sample_idx] @ mp["W_pix"] + mp["b_pix"]
                    mem_flat = run_pixfeat_through_target_memenc(
                        L_pred, pix_hat.unsqueeze(0), [(v, 0)], device
                    )[0]
                    ptr_use = ptr_hat

                mem_4d = mem_flat.reshape(64, 64, 64).permute(2, 0, 1).unsqueeze(0)
                per_v[v] = evaluate_live_cond_injection(L_pred, v, mem_4d, ptr_use, device)

            mean_s = {k: float(np.mean([per_v[v][k] for v in TEST_VIDEOS])) for k in per_v[TEST_VIDEOS[0]]}
            live_results[pair][method] = {"per_video": per_v, "mean": mean_s}
            print(
                f"{pair} {method:<15} | f1: {mean_s['frame1_iou']:5.2f} | "
                f"1-6: {mean_s['early_1_6_iou']:5.2f} | 17+: {mean_s['late_17_end_iou']:5.2f} | All: {mean_s['all_iou']:5.2f}"
            )

    summary = {
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
        "fit_videos": FIT_VIDEOS,
        "test_videos": TEST_VIDEOS,
        "frames_per_video": FRAMES_PER_VIDEO,
        "part1_offline_r2": pair_results,
        "part2_live_iou": live_results,
    }
    out_json = OUT_DIR / "results.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved results to {out_json} ({summary['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
