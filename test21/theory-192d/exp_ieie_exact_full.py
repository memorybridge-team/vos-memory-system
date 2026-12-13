#!/usr/bin/env python3
"""
전자공학회 논문과 100% 동일한 학습·검증·테스트 데이터셋 분할 기반 192D/256D 선형 변환 J&F 실험.

정확한 데이터셋 분할 (논문 §3.1, §3.2, §IV):
  - 학습 (Train):
      MOSEv2 (seed 7, mosev2_90_05_05_v1 role=='train'): 2,963개 영상 (18,738 rollout cases)
      LVOSv2 (official train)                          :   420개 영상 ( 1,803 rollout cases)
      합계: 3,383개 영상 / 20,541개 rollout cases (~294,793 paired records)
  - 검증 (Validation — Ridge alpha 선택용, 논문 §3.2 동일 가중 R^2 기준):
      MOSEv2 (role=='validation'): 166개 영상 (993 rollout cases)
      LVOSv2 (official valid)    : 140개 영상 (714 rollout cases)
      합계: 306개 영상 / 1,707개 rollout cases (~25,311 paired records)
      (* MOSEv2 internal-test 166개 영상은 엄격히 제외)
  - 테스트 (Test — 50% 전환, 공식 J, F, J&F):
      PUMaVOS: 24개 영상 (26개 객체)
      VOST val: 70개 영상 (114개 객체)

실행 단계:
  1) --mode fit-rollout               : 정확한 20,541 train / 1,707 val rollout states로 W_ptr, W_mem_rollout 적합
  2) --mode extract-gram --shard s/2  : 정확한 3,383 train / 306 val 영상 전체에서 64D/192D/256D FP64 Gram 누적 (2 GPU 병렬)
  3) --mode solve                     : Gram 병합 + 논문 검증 분할로 alpha 선택 + PUMaVOS/VOST 오프라인 R^2 + mappers 저장
  4) --mode eval --target B+|L        : PUMaVOS + VOST 전체 50% 전환 공식 J&F 평가 (2 GPU 병렬)
"""

import argparse
import gc
import json
import os
import re
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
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
STATES_ROOT = Path("/workspace/states")
CATALOG_PATH = STATES_ROOT / "indexes/catalog.json"
MOSE_SPLIT_PATH = Path("/workspace/j700qtcgrg/CMMT-training-contracts/splits/mosev2_90_05_05_v1/split_manifest.json")

LVOS_ROOT = Path("/workspace/j700qtcgrg/CMMT/data/LVOSv2/extracted")
MOSE_TRAIN_ROOT = Path("/workspace/j700qtcgrg/CMMT/data/MOSEv2/extracted/train")
PUMAVOS_ROOT = Path("/workspace/j700qtcgrg/CMMT/data/PUMaVOS/extracted/PUBLIC_PUMaVOS")
VOST_ROOT = Path("/workspace/j700qtcgrg/datasets/VOST/extracted/VOST")

RUN_ROOT = Path("/workspace/exp-ieie-exact-192d-20261211")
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
ALPHAS = [0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0]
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


def load_ieie_splits():
    """정확한 전자공학회 논문 split 반환: (train_rows, val_rows, video_lists)."""
    split_manifest = json.loads(MOSE_SPLIT_PATH.read_text())
    mose_role = {v["video_id"]: v["role"] for v in split_manifest["membership"]}
    catalog = json.loads(CATALOG_PATH.read_text())

    train_rows, val_rows = [], []
    video_sets = {
        "mose_train": set(),
        "mose_val": set(),
        "lvos_train": set(),
        "lvos_val": set(),
    }

    for r in catalog:
        ds = r.get("dataset")
        al = r.get("alignment") or {}
        vid = al.get("video_id") or (r.get("case") or {}).get("video_id")
        osplit = r.get("official_split")
        if not vid:
            continue
        if ds == "MOSEv2":
            role = mose_role.get(vid)
            if role == "train":
                train_rows.append(("mose", vid, r))
                video_sets["mose_train"].add(vid)
            elif role == "validation":
                val_rows.append(("mose", vid, r))
                video_sets["mose_val"].add(vid)
            # internal-test 및 official validation은 논문과 동일하게 제외
        elif ds == "LVOSv2":
            if osplit == "train":
                train_rows.append(("lvos", vid, r))
                video_sets["lvos_train"].add(vid)
            elif osplit in ("validation", "valid", "val"):
                val_rows.append(("lvos", vid, r))
                video_sets["lvos_val"].add(vid)

    return train_rows, val_rows, {k: sorted(v) for k, v in video_sets.items()}


class GramAcc:
    """FP64 스트리밍 충분통계 누적기 (N, sum_x, sum_y, xtx, xty, yty_diag)."""

    def __init__(self, d_in: int, d_out: int, device: torch.device):
        self.d_in = d_in
        self.d_out = d_out
        self.device = device
        self.n = 0
        self.sum_x = torch.zeros(d_in, dtype=torch.float64, device=device)
        self.sum_y = torch.zeros(d_out, dtype=torch.float64, device=device)
        self.xtx = torch.zeros((d_in, d_in), dtype=torch.float64, device=device)
        self.xty = torch.zeros((d_in, d_out), dtype=torch.float64, device=device)
        self.yty_sum = 0.0
        self.y_sq_sum = torch.zeros(d_out, dtype=torch.float64, device=device)

    def add(self, X: torch.Tensor, Y: torch.Tensor):
        xb = X.to(self.device, dtype=torch.float64)
        yb = Y.to(self.device, dtype=torch.float64)
        self.n += xb.shape[0]
        self.sum_x += xb.sum(dim=0)
        self.sum_y += yb.sum(dim=0)
        self.xtx += xb.T @ xb
        self.xty += xb.T @ yb
        y_sq = yb.square().sum(dim=0)
        self.y_sq_sum += y_sq
        self.yty_sum += float(y_sq.sum().item())

    def to_dict(self):
        return {
            "d_in": self.d_in,
            "d_out": self.d_out,
            "n": self.n,
            "sum_x": self.sum_x.cpu(),
            "sum_y": self.sum_y.cpu(),
            "xtx": self.xtx.cpu(),
            "xty": self.xty.cpu(),
            "y_sq_sum": self.y_sq_sum.cpu(),
            "yty_sum": self.yty_sum,
        }

    @staticmethod
    def merge_dicts(dicts: list):
        out = {
            "d_in": dicts[0]["d_in"],
            "d_out": dicts[0]["d_out"],
            "n": sum(d["n"] for d in dicts),
            "sum_x": sum(d["sum_x"] for d in dicts),
            "sum_y": sum(d["sum_y"] for d in dicts),
            "xtx": sum(d["xtx"] for d in dicts),
            "xty": sum(d["xty"] for d in dicts),
            "y_sq_sum": sum(d["y_sq_sum"] for d in dicts),
            "yty_sum": sum(d["yty_sum"] for d in dicts),
        }
        return out


def solve_from_gram(g: dict, alpha: float):
    n = g["n"]
    d_in = g["d_in"]
    mu_x = g["sum_x"] / n
    mu_y = g["sum_y"] / n
    G = g["xtx"] / n - torch.outer(mu_x, mu_x)
    C = g["xty"] / n - torch.outer(mu_x, mu_y)
    lam = alpha * (float(torch.trace(G).item()) / d_in)
    if lam == 0.0:
        W = torch.linalg.pinv(G, rcond=1e-10) @ C
    else:
        W = torch.linalg.solve(G + lam * torch.eye(d_in, dtype=torch.float64), C)
    b = mu_y - mu_x @ W
    return W, b


def eval_gram_r2(g: dict, W: torch.Tensor, b: torch.Tensor):
    """충분통계만으로 정확한 FP64 Val SSE 및 R^2 계산 (재읽기 불필요!)."""
    n = g["n"]
    # SSE = sum ||xW + b - y||^2
    # = tr(W^T (xtx) W) + 2 sum_x^T W b + n ||b||^2 - 2 tr(W^T xty) - 2 b^T sum_y + yty_sum
    term1 = float(torch.sum(W * (g["xtx"] @ W)).item())
    term2 = float((2.0 * (g["sum_x"] @ W) @ b).item())
    term3 = float(n * (b @ b).item())
    term4 = float(-2.0 * torch.sum(W * g["xty"]).item())
    term5 = float(-2.0 * (b @ g["sum_y"]).item())
    term6 = float(g["yty_sum"])
    sse = max(0.0, term1 + term2 + term3 + term4 + term5 + term6)

    mu_y = g["sum_y"] / n
    sst = float((g["y_sq_sum"] - n * mu_y.square()).sum().item())
    r2 = 1.0 - sse / sst
    mse = sse / (n * g["d_out"])
    return {"r2": r2, "mse": mse}


def select_alpha_ieie(g_train: dict, g_val_mose: dict, g_val_lvos: dict):
    """논문 §3.2 규약: MOSEv2 val과 LVOSv2 val의 R^2 동일 가중 평균 최대화 (동률 1e-8 이내 작은 alpha)."""
    best_a, best_q, best_W, best_b = None, -1e9, None, None
    sweep = []
    for a in ALPHAS:
        W, b = solve_from_gram(g_train, a)
        rm = eval_gram_r2(g_val_mose, W, b)
        rl = eval_gram_r2(g_val_lvos, W, b)
        q = 0.5 * (rm["r2"] + rl["r2"])
        sweep.append({"alpha": a, "mose_val_r2": rm["r2"], "lvos_val_r2": rl["r2"], "mean_r2": q})
        if q > best_q + 1e-8:
            best_q, best_a, best_W, best_b = q, a, W, b
    return best_W.float(), best_b.float(), best_a, best_q, sweep


# ==================== Mode 1: Exact Rollout Fit (W_ptr & W_mem_rollout) ====================

def run_fit_rollout():
    t0 = time.time()
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    train_rows, val_rows, vsets = load_ieie_splits()
    print(
        f"Exact IEIE split loaded: train={len(train_rows)} cases "
        f"(MOSE {len(vsets['mose_train'])}v, LVOS {len(vsets['lvos_train'])}v), "
        f"val={len(val_rows)} cases (MOSE {len(vsets['mose_val'])}v, LVOS {len(vsets['lvos_val'])}v)",
        flush=True,
    )

    def make_accs():
        return {
            tgt: {
                "ptr": GramAcc(256, 256, device),
                "mem": GramAcc(64, 64, device),
            }
            for tgt in ["B+", "L"]
        }

    acc_tr = make_accs()
    acc_va_mose = make_accs()
    acc_va_lvos = make_accs()
    tgt_key_map = {"B+": "base_plus", "L": "large"}

    def _load_one(item):
        ds, vid, r = item
        s_obj = torch.load(STATES_ROOT / r["small"], map_location="cpu", weights_only=False)["canonical_state"]
        val_mask = s_obj.validity[0, 0]
        if not val_mask.any():
            return None
        ps = s_obj.object_pointer[0, 0][val_mask]
        xs = s_obj.spatial_memory[0, 0][val_mask].permute(0, 2, 3, 1).reshape(-1, 64)
        out_t = {}
        for tgt, col in tgt_key_map.items():
            t_obj = torch.load(STATES_ROOT / r[col], map_location="cpu", weights_only=False)["canonical_state"]
            out_t[tgt] = (
                t_obj.object_pointer[0, 0][val_mask],
                t_obj.spatial_memory[0, 0][val_mask].permute(0, 2, 3, 1).reshape(-1, 64),
            )
        return ds, int(val_mask.sum().item()), ps, xs, out_t

    def accumulate_split(rows, split_name):
        n_rec = 0
        done = 0
        batch_sz = 32
        with ThreadPoolExecutor(max_workers=4) as ex:
            for b0 in range(0, len(rows), batch_sz):
                batch_rows = rows[b0 : b0 + batch_sz]
                for res in ex.map(_load_one, batch_rows):
                    done += 1
                    if res is None:
                        continue
                    ds, nr, ps, xs, out_t = res
                    n_rec += nr
                    for tgt in tgt_key_map:
                        pt, xt = out_t[tgt]
                        if split_name == "train":
                            acc_tr[tgt]["ptr"].add(ps, pt)
                            acc_tr[tgt]["mem"].add(xs, xt)
                        elif ds == "mose":
                            acc_va_mose[tgt]["ptr"].add(ps, pt)
                            acc_va_mose[tgt]["mem"].add(xs, xt)
                        else:
                            acc_va_lvos[tgt]["ptr"].add(ps, pt)
                            acc_va_lvos[tgt]["mem"].add(xs, xt)
                    del ps, xs, out_t
                    if done % 2000 == 0 or done == len(rows):
                        print(
                            f"  [{split_name}] {done}/{len(rows)} cases ({n_rec} valid records) in {time.time()-t0:.1f}s",
                            flush=True,
                        )
        return n_rec

    n_tr_rec = accumulate_split(train_rows, "train")
    n_va_rec = accumulate_split(val_rows, "val")
    print(f"Total valid rollout records: train={n_tr_rec}, val={n_va_rec}", flush=True)

    out = {"n_train_records": n_tr_rec, "n_val_records": n_va_rec, "pairs": {}}
    for tgt in ["B+", "L"]:
        pair = f"S->{tgt}"
        Wptr, bptr, aptr, qptr, sw_ptr = select_alpha_ieie(
            acc_tr[tgt]["ptr"].to_dict(),
            acc_va_mose[tgt]["ptr"].to_dict(),
            acc_va_lvos[tgt]["ptr"].to_dict(),
        )
        Wmem, bmem, amem, qmem, sw_mem = select_alpha_ieie(
            acc_tr[tgt]["mem"].to_dict(),
            acc_va_mose[tgt]["mem"].to_dict(),
            acc_va_lvos[tgt]["mem"].to_dict(),
        )
        print(
            f"  {pair} rollout fit -> W_mem_rollout alpha={amem} val_mean_R2={qmem:.4f} (norm={Wmem.norm():.1f}) | "
            f"W_ptr alpha={aptr} val_mean_R2={qptr:.4f} (norm={Wptr.norm():.1f})",
            flush=True,
        )
        out["pairs"][pair] = {
            "W_ptr": Wptr, "b_ptr": bptr, "a_ptr": aptr, "val_ptr_r2": qptr, "sweep_ptr": sw_ptr,
            "W_mem_rollout": Wmem, "b_mem_rollout": bmem, "a_mem_rollout": amem, "val_mem_r2": qmem, "sweep_mem": sw_mem,
        }

    torch.save(out, RUN_ROOT / "rollout_mappers.pt")
    print(f"Saved rollout_mappers.pt in {time.time()-t0:.1f}s", flush=True)


# ==================== Mode 2: Exact Full-Split 3,383 Train / 306 Val 256D Gram Extraction ====================

def collect_video_frames(ds: str, split: str, video_ids: list, frames_per_video: int = 2):
    """정확한 논문 영상 목록에서 영상당 2프레임(최초 + 중간 주석 프레임) 수집."""
    if ds == "mose":
        root = MOSE_TRAIN_ROOT
    elif ds == "lvos":
        root = LVOS_ROOT / ("train" if split == "train" else "valid")
    else:
        raise ValueError(ds)

    samples = []
    for vid in video_ids:
        ann_dir = root / "Annotations" / vid
        img_dir = root / "JPEGImages" / vid
        if not ann_dir.exists() or not img_dir.exists():
            continue
        anns = sorted(ann_dir.glob("*.png"), key=natural)
        if not anns:
            continue
        # 첫 가시 프레임 찾기
        first_item = None
        for idx, ap in enumerate(anns):
            lbl = read_label(ap)
            ids = [int(x) for x in np.unique(lbl) if 0 < x < 255]
            if ids:
                ip = img_dir / (ap.stem + ".jpg")
                if ip.exists():
                    first_item = (idx, ids[0], ip, ap)
                    break
        if first_item is None:
            continue
        idx0, oid, ip0, ap0 = first_item
        samples.append((ds, split, vid, oid, ip0, ap0))

        # 두 번째 프레임: 중간 시점에서 같은 객체가 보이는 프레임
        if frames_per_video >= 2 and len(anns) > idx0 + 2:
            mid = idx0 + (len(anns) - 1 - idx0) // 2
            # mid 근처에서 해당 oid가 보이는 프레임 탐색
            for off in [0, 1, -1, 2, -2, 4, -4, 8, -8]:
                ci = mid + off
                if idx0 < ci < len(anns):
                    ap_m = anns[ci]
                    ip_m = img_dir / (ap_m.stem + ".jpg")
                    if ip_m.exists():
                        lbl_m = read_label(ap_m)
                        if (lbl_m == oid).any():
                            samples.append((ds, split, vid, oid, ip_m, ap_m))
                            break
    return samples


def load_img_mask_1024(img_path: Path, ann_path: Path, obj_id: int):
    img = Image.open(img_path).convert("RGB").resize((1024, 1024), Image.BILINEAR)
    img_t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    img_t = (img_t - IMG_MEAN) / IMG_STD
    lbl = read_label(ann_path)
    mask_bin = (lbl == obj_id).astype(np.float32)
    mask_1024 = F.interpolate(
        torch.from_numpy(mask_bin).unsqueeze(0).unsqueeze(0), size=(1024, 1024), mode="nearest"
    )
    return img_t, mask_1024


def compute_null_basis(out_proj_weight: torch.Tensor):
    W = out_proj_weight.detach().double().reshape(64, 256)
    _, _, Vh = torch.linalg.svd(W, full_matrices=True)
    return Vh[:64, :].T.contiguous().float(), Vh[64:, :].T.contiguous().float()


@torch.no_grad()
def forward_one_frame(predictor, fuser_buf, img_t, mask_1024):
    backbone_out = predictor.forward_image(img_t)
    _, vision_feats, _, feat_sizes = predictor._prepare_backbone_features(backbone_out)
    H, W = feat_sizes[-1]
    pix_feat = vision_feats[-1].permute(1, 2, 0).view(1, predictor.hidden_dim, H, W)
    high_res = [
        x.permute(1, 2, 0).view(x.size(1), x.size(2), *s)
        for x, s in zip(vision_feats[:-1], feat_sizes[:-1])
    ]
    _, high_res_masks, _, _, _, _, obj_score = predictor._use_mask_as_output(
        pix_feat, high_res, mask_1024
    )
    maskmem_feats, _ = predictor._encode_new_memory(
        current_vision_feats=vision_feats,
        feat_sizes=feat_sizes,
        pred_masks_high_res=high_res_masks,
        object_score_logits=obj_score,
        is_mask_from_pts=False,
    )
    pix_flat = pix_feat[0].permute(1, 2, 0).reshape(-1, 256)
    fuser_flat = fuser_buf["out"][0].permute(1, 2, 0).reshape(-1, 256)
    mem_flat = maskmem_feats[0].permute(1, 2, 0).reshape(-1, 64)
    return pix_flat, fuser_flat, mem_flat


def run_extract_gram(shard: int, shards: int, frames_per_video: int = 2):
    t0 = time.time()
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    _, _, vsets = load_ieie_splits()

    all_samps = []
    all_samps += collect_video_frames("mose", "train", vsets["mose_train"], frames_per_video)
    all_samps += collect_video_frames("lvos", "train", vsets["lvos_train"], frames_per_video)
    all_samps += collect_video_frames("mose", "val", vsets["mose_val"], frames_per_video)
    all_samps += collect_video_frames("lvos", "val", vsets["lvos_val"], frames_per_video)
    my_samps = all_samps[shard::shards]
    print(
        f"[Shard {shard}/{shards}] Total frames={len(all_samps)}, my frames={len(my_samps)} on {torch.cuda.get_device_name(device)}",
        flush=True,
    )

    preds = {}
    fbufs = {}
    handles = []
    for m in ["S", "B+", "L"]:
        cfg, ckpt = MODELS[m]
        p = build_sam2_video_predictor(cfg, str(ckpt), device=device)
        p.eval()
        buf = {}

        def _make_hook(b):
            def _h(mod, inp, out):
                b["out"] = out.detach()
            return _h

        handles.append(p.memory_encoder.fuser.register_forward_hook(_make_hook(buf)))
        preds[m] = p
        fbufs[m] = buf

    V_row_S, V_null_S = compute_null_basis(preds["S"].memory_encoder.out_proj.weight.cpu())
    Vn_dev = V_null_S.to(device)

    buckets = ["train", "val_mose", "val_lvos"]
    grams = {
        b: {
            tgt: {
                "mem": GramAcc(64, 64, device),
                "null": GramAcc(192, 64, device),
                "fuser": GramAcc(256, 64, device),
                "pix": GramAcc(256, 256, device),
            }
            for tgt in ["B+", "L"]
        }
        for b in buckets
    }

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i, (ds, split, vid, oid, ip, ap) in enumerate(my_samps):
            img_t, mask_1024 = load_img_mask_1024(ip, ap, oid)
            img_t = img_t.to(device, non_blocking=True)
            mask_1024 = mask_1024.to(device, non_blocking=True)

            pix_s, fus_s, mem_s = forward_one_frame(preds["S"], fbufs["S"], img_t, mask_1024)
            null_s = fus_s.float() @ Vn_dev

            bkey = "train" if split == "train" else f"val_{ds}"
            for tgt in ["B+", "L"]:
                pix_t, _, mem_t = forward_one_frame(preds[tgt], fbufs[tgt], img_t, mask_1024)
                grams[bkey][tgt]["mem"].add(mem_s, mem_t)
                grams[bkey][tgt]["null"].add(null_s, mem_t)
                grams[bkey][tgt]["fuser"].add(fus_s, mem_t)
                grams[bkey][tgt]["pix"].add(pix_s, pix_t)

            if (i + 1) % 250 == 0 or (i + 1) == len(my_samps):
                rate = (i + 1) / max(1e-6, time.time() - t0)
                eta = (len(my_samps) - (i + 1)) / rate
                print(
                    f"  [Shard {shard}] {i+1}/{len(my_samps)} frames ({rate:.1f} f/s, ETA {eta/60:.1f}m)",
                    flush=True,
                )

    for h in handles:
        h.remove()

    payload = {
        "shard": shard,
        "shards": shards,
        "n_frames": len(my_samps),
        "S_V_row": V_row_S,
        "S_V_null": V_null_S,
        "no_obj_embed_spatial": {m: preds[m].no_obj_embed_spatial.detach().cpu().float() for m in ["S", "B+", "L"]},
        "no_obj_ptr": {m: preds[m].no_obj_ptr.detach().cpu().float() for m in ["S", "B+", "L"]},
        "grams": {
            b: {tgt: {k: v.to_dict() for k, v in grams[b][tgt].items()} for tgt in ["B+", "L"]}
            for b in buckets
        },
    }
    out_p = RUN_ROOT / f"gram_shard{shard}.pt"
    torch.save(payload, out_p)
    print(f"[Shard {shard}] Saved {out_p} in {(time.time()-t0)/60:.1f}m", flush=True)


# ==================== Mode 3: Merge Grams, Solve & Offline R^2 ====================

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


def eval_r2_tensors(Y_pred: torch.Tensor, Y_true: torch.Tensor):
    yp, yt = Y_pred.double(), Y_true.double()
    sse = (yp - yt).square().sum().item()
    sst = (yt - yt.mean(dim=0, keepdim=True)).square().sum().item()
    cos = F.cosine_similarity(yp, yt, dim=-1).mean().item()
    return {"r2": 1.0 - sse / sst, "mse": sse / yt.numel(), "cos": cos}


def run_solve(shards: int = 2):
    t0 = time.time()
    device = torch.device("cuda")
    rollout = torch.load(RUN_ROOT / "rollout_mappers.pt", map_location="cpu", weights_only=False)
    shard_objs = [torch.load(RUN_ROOT / f"gram_shard{s}.pt", map_location="cpu", weights_only=False) for s in range(shards)]

    buckets = ["train", "val_mose", "val_lvos"]
    merged = {
        b: {
            tgt: {
                k: GramAcc.merge_dicts([so["grams"][b][tgt][k] for so in shard_objs])
                for k in ["mem", "null", "fuser", "pix"]
            }
            for tgt in ["B+", "L"]
        }
        for b in buckets
    }

    print(
        f"Merged TF Grams: train={merged['train']['B+']['mem']['n']:,} tokens "
        f"({merged['train']['B+']['mem']['n']//4096} frames), "
        f"val_mose={merged['val_mose']['B+']['mem']['n']:,}, val_lvos={merged['val_lvos']['B+']['mem']['n']:,}",
        flush=True,
    )

    mappers = {
        "S_V_row": shard_objs[0]["S_V_row"],
        "S_V_null": shard_objs[0]["S_V_null"],
        "no_obj_embed_spatial": shard_objs[0]["no_obj_embed_spatial"],
        "no_obj_ptr": shard_objs[0]["no_obj_ptr"],
        "pairs": {},
    }
    report = {"val": {}, "test_offline": {}}

    for tgt in ["B+", "L"]:
        pair = f"S->{tgt}"
        rp = rollout["pairs"][pair]
        entry = {
            "W_ptr": rp["W_ptr"],
            "b_ptr": rp["b_ptr"],
            "a_ptr": rp["a_ptr"],
            "W_mem_rollout": rp["W_mem_rollout"],
            "b_mem_rollout": rp["b_mem_rollout"],
            "a_mem_rollout": rp["a_mem_rollout"],
        }
        val_info = {
            "ptr_rollout_val_r2": rp["val_ptr_r2"],
            "mem_rollout_val_r2": rp["val_mem_r2"],
        }
        for kind in ["mem", "null", "fuser", "pix"]:
            W, b, a, q, sw = select_alpha_ieie(
                merged["train"][tgt][kind],
                merged["val_mose"][tgt][kind],
                merged["val_lvos"][tgt][kind],
            )
            entry[f"W_{kind}"] = W
            entry[f"b_{kind}"] = b
            entry[f"a_{kind}"] = a
            val_info[kind] = {"alpha": a, "val_mean_r2": q, "sweep": sw}
            print(
                f"  {pair} TF {kind:<5}: alpha={a:<6} val_mean_R2={q:.4f} (norm={W.norm():.1f})",
                flush=True,
            )
        mappers["pairs"][pair] = entry
        report["val"][pair] = val_info

    # Unseen PUMaVOS & VOST prompt offline R^2
    preds, fbufs, handles = {}, {}, []
    for m in ["S", "B+", "L"]:
        cfg, ckpt = MODELS[m]
        p = build_sam2_video_predictor(cfg, str(ckpt), device=device)
        p.eval()
        buf = {}

        def _mk(b):
            def _h(mod, inp, out):
                b["out"] = out.detach()
            return _h

        handles.append(p.memory_encoder.fuser.register_forward_hook(_mk(buf)))
        preds[m] = p
        fbufs[m] = buf

    Vn = mappers["S_V_null"].to(device)
    for ds in ["pumavos", "vost"]:
        samps = []
        for vn in list_dataset_videos(ds):
            v = Video(ds, vn)
            for oid, st, _ in v.objects():
                samps.append((vn, oid, v.frames[st], v.masks[st]))

        xs_m, xs_n, xs_f, xs_p = [], [], [], []
        yt_m = {"B+": [], "L": []}
        pix_me = {"B+": [], "L": []}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for vn, oid, ip, ap in samps:
                img_t, mask_1024 = load_img_mask_1024(ip, ap, oid)
                img_t, mask_1024 = img_t.to(device), mask_1024.to(device)
                ps, fs, ms = forward_one_frame(preds["S"], fbufs["S"], img_t, mask_1024)
                xs_m.append(ms.cpu().float())
                xs_n.append((fs.float() @ Vn).cpu().float())
                xs_f.append(fs.cpu().float())
                xs_p.append(ps.cpu().float())

                high_res = mask_1024.float() * 20.0 - 10.0
                m_enc_in = torch.sigmoid(high_res) * 20.0 - 10.0
                for tgt in ["B+", "L"]:
                    _, _, mt = forward_one_frame(preds[tgt], fbufs[tgt], img_t, mask_1024)
                    yt_m[tgt].append(mt.cpu().float())
                    pair = f"S->{tgt}"
                    Wp = mappers["pairs"][pair]["W_pix"].to(device)
                    bp = mappers["pairs"][pair]["b_pix"].to(device)
                    pf_hat = (ps.float() @ Wp + bp).reshape(64, 64, 256).permute(2, 0, 1).unsqueeze(0)
                    mo = preds[tgt].memory_encoder(pf_hat, m_enc_in, skip_mask_sigmoid=True)
                    pix_me[tgt].append(mo["vision_features"][0].permute(1, 2, 0).reshape(-1, 64).cpu().float())

        Xm = torch.cat(xs_m, dim=0)
        Xn = torch.cat(xs_n, dim=0)
        Xf = torch.cat(xs_f, dim=0)
        for tgt in ["B+", "L"]:
            pair = f"S->{tgt}"
            mp = mappers["pairs"][pair]
            Ym = torch.cat(yt_m[tgt], dim=0)
            Ym_pix = torch.cat(pix_me[tgt], dim=0)
            res = {
                "direct": eval_r2_tensors(Xm, Ym),
                "mem_64d_rollout": eval_r2_tensors(Xm @ mp["W_mem_rollout"] + mp["b_mem_rollout"], Ym),
                "mem_64d_tf": eval_r2_tensors(Xm @ mp["W_mem"] + mp["b_mem"], Ym),
                "null_192d": eval_r2_tensors(Xn @ mp["W_null"] + mp["b_null"], Ym),
                "fuser_256d": eval_r2_tensors(Xf @ mp["W_fuser"] + mp["b_fuser"], Ym),
                "pix_256d_me": eval_r2_tensors(Ym_pix, Ym),
            }
            report["test_offline"].setdefault(pair, {})[ds] = res
            print(
                f"  TEST {pair} [{ds:<7}] R^2: direct={res['direct']['r2']:.4f} | "
                f"64D_roll={res['mem_64d_rollout']['r2']:.4f} | 64D_tf={res['mem_64d_tf']['r2']:.4f} | "
                f"Null192={res['null_192d']['r2']:.4f} | Fuser256={res['fuser_256d']['r2']:.4f} "
                f"(Δ={res['fuser_256d']['r2']-res['mem_64d_tf']['r2']:+.4f}) | Pix256->ME={res['pix_256d_me']['r2']:.4f}",
                flush=True,
            )

    for h in handles:
        h.remove()

    torch.save(mappers, RUN_ROOT / "mappers_ieie_exact.pt")
    (RUN_ROOT / "offline_r2_exact.json").write_text(json.dumps(report, indent=2))
    print(f"Saved mappers_ieie_exact.pt & offline_r2_exact.json in {time.time()-t0:.1f}s", flush=True)


# ==================== Mode 4: Full 50% Switch Official J&F Evaluation ====================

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


def rollout_source_with_hooks(small, video: Video, obj: int, start: int, end: int, switch: int, metrics):
    frames = Frames(video, small.image_size)
    state = fresh(small, frames)
    prompt = video.labels(start)[0] == obj

    last_fuser = [None]
    last_pix = [None]

    def hook_fuser(mod, inp, out):
        last_fuser[0] = out.detach().cpu().bfloat16()

    def hook_memenc_pre(mod, inp):
        last_pix[0] = inp[0].detach().cpu().bfloat16()

    h1 = small.memory_encoder.fuser.register_forward_hook(hook_fuser)
    h2 = small.memory_encoder.register_forward_pre_hook(hook_memenc_pre)
    scores, fuser_by_frame = {}, {}
    pix_start, exported = None, None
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
    K, C, H, W_sp = x_bchw.shape
    return (x_bchw.permute(0, 2, 3, 1).reshape(-1, C).float() @ W + b).reshape(K, H, W_sp, -1).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def build_canonicals(small, target, canonical_s, fuser_by_f, pix_start, prompt_mask, payload, target_key, device):
    pair = f"S->{target_key}"
    mp = payload["pairs"][pair]
    Vn = payload["S_V_null"].to(device)
    s_no_obj = payload["no_obj_embed_spatial"]["S"].to(device).view(1, 64, 1, 1)
    t_no_obj = payload["no_obj_embed_spatial"][target_key].to(device).view(1, 64, 1, 1)

    x_mem = canonical_s.spatial_memory[0, 0].to(device).float()
    p_src = canonical_s.object_pointer[0, 0].to(device).float()
    cond = canonical_s.is_conditioning[0, 0].to(device)
    valid = canonical_s.validity[0, 0].to(device)
    fidxs = canonical_s.frame_indices[0, 0].tolist()
    pres = canonical_s.presence_logits[0, 0].reshape(-1).to(device)
    K = x_mem.shape[0]
    occ_recent = (~cond) & valid & (pres <= 0.0)

    fuser_stack = torch.zeros((K, 256, 64, 64), device=device, dtype=torch.float32)
    has_fuser = torch.zeros(K, device=device, dtype=torch.bool)
    for k, f in enumerate(fidxs):
        if valid[k] and f in fuser_by_f:
            fuser_stack[k] = fuser_by_f[f][0].to(device=device, dtype=torch.float32)
            has_fuser[k] = True

    ci = torch.where(cond & valid)[0].tolist()[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        check_mem = small.memory_encoder.out_proj(fuser_stack[ci : ci + 1])
    diff_max = float((check_mem[0].float() - x_mem[ci]).abs().max().item())
    if diff_max > 0.05:
        raise RuntimeError(f"Fuser sanity mismatch: {diff_max}")

    Wptr, bptr = mp["W_ptr"].to(device), mp["b_ptr"].to(device)
    ptr_hat = p_src @ Wptr + bptr

    # 1) mem_64d_rollout (exact 294,793 rollout-state fit)
    Wmr, bmr = mp["W_mem_rollout"].to(device), mp["b_mem_rollout"].to(device)
    mem_64_roll = apply_linear_spatial(x_mem, Wmr, bmr)

    # 2) mem_64d_tf (3,383-video TF fit, strip/re-add no_obj_embed_spatial on occluded recent slots for exact fairness)
    Wm, bm = mp["W_mem"].to(device), mp["b_mem"].to(device)
    x_mem_content = x_mem.clone()
    if occ_recent.any():
        x_mem_content[occ_recent] = x_mem_content[occ_recent] - s_no_obj
    mem_64_tf = apply_linear_spatial(x_mem_content, Wm, bm)
    if occ_recent.any():
        mem_64_tf[occ_recent] = mem_64_tf[occ_recent] + t_no_obj

    # 3) null_192d & 4) fuser_256d_all (same 3,383-video TF fit, add target no_obj_embed_spatial on occluded recent)
    Wn, bn = mp["W_null"].to(device), mp["b_null"].to(device)
    Wf, bf = mp["W_fuser"].to(device), mp["b_fuser"].to(device)
    fuser_flat = fuser_stack.permute(0, 2, 3, 1).reshape(-1, 256)
    mem_null = ((fuser_flat @ Vn) @ Wn + bn).reshape(K, 64, 64, 64).permute(0, 3, 1, 2).contiguous()
    mem_f256 = (fuser_flat @ Wf + bf).reshape(K, 64, 64, 64).permute(0, 3, 1, 2).contiguous()
    if occ_recent.any():
        mem_null[occ_recent] = mem_null[occ_recent] + t_no_obj
        mem_f256[occ_recent] = mem_f256[occ_recent] + t_no_obj
    missing = ~has_fuser
    if missing.any():
        mem_null[missing] = mem_64_roll[missing]
        mem_f256[missing] = mem_64_roll[missing]

    # 5) fuser_256d_cond (cond slot만 256D Fuser, recent 6프레임은 rollout 64D)
    mem_f256_cond = mem_64_roll.clone()
    mem_f256_cond[ci] = mem_f256[ci]

    # 6) pix_256d_cond_me (cond slot만 256D pix_feat -> Target MemoryEncoder, recent 6프레임은 rollout 64D)
    mem_pix_cond = mem_64_roll.clone()
    Wp, bp = mp["W_pix"].to(device), mp["b_pix"].to(device)
    pf_s = pix_start[0].to(device).float().permute(1, 2, 0).reshape(-1, 256)
    pf_t = (pf_s @ Wp + bp).reshape(64, 64, 256).permute(2, 0, 1).unsqueeze(0)
    mask_1024 = F.interpolate(
        torch.from_numpy(prompt_mask.astype(np.float32)).unsqueeze(0).unsqueeze(0),
        size=(1024, 1024),
        mode="nearest",
    ).to(device)
    mask_for_mem = torch.sigmoid(mask_1024 * 20.0 - 10.0) * 20.0 - 10.0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        mo = target.memory_encoder(pf_t, mask_for_mem, skip_mask_sigmoid=True)
    mem_pix_cond[ci] = mo["vision_features"][0].float()

    def mk(sp, pt):
        return canonical_s.with_continuous(
            spatial_memory=sp[None, None].bfloat16().cpu(),
            object_pointer=pt[None, None].float().cpu(),
            presence_logits=canonical_s.presence_logits.clone(),
            positional_information={"policy": "regenerate_at_target"},
        )

    return [
        ("direct", mk(x_mem, p_src)),
        ("mem_64d_rollout", mk(mem_64_roll, ptr_hat)),
        ("mem_64d_tf", mk(mem_64_tf, ptr_hat)),
        ("null_192d", mk(mem_null, ptr_hat)),
        ("fuser_256d_all", mk(mem_f256, ptr_hat)),
        ("fuser_256d_cond", mk(mem_f256_cond, ptr_hat)),
        ("pix_256d_cond_me", mk(mem_pix_cond, ptr_hat)),
    ], diff_max


def run_continuations(target, video: Video, canonicals, switch: int, obj: int, end: int, metrics):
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
        "mem_64d_rollout",
        "mem_64d_tf",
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
        f"# Exact IEIE Split: S->{target_key} on {dataset.upper()} (50% switch, n={len(cases)} cases)",
        "",
        "| Method | J | F | **J&F** | Δ vs Target | Δ vs 64D_roll | Δ vs 64D_tf | +1…6 | +7…16 | +17…100 | +101… | Collapse(<-20) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in methods:
        vc = [c for c in cases if c["methods"][m]["all"]["JF"] is not None]
        j_m = float(np.mean([c["methods"][m]["all"]["J"] for c in vc]))
        f_m = float(np.mean([c["methods"][m]["all"]["F"] for c in vc]))
        jf_m = float(np.mean([c["methods"][m]["all"]["JF"] for c in vc]))
        d_t = [c["methods"][m]["all"]["JF"] - c["methods"]["target_native"]["all"]["JF"] for c in vc]
        d_64r = [c["methods"][m]["all"]["JF"] - c["methods"]["mem_64d_rollout"]["all"]["JF"] for c in vc]
        d_64t = [c["methods"][m]["all"]["JF"] - c["methods"]["mem_64d_tf"]["all"]["JF"] for c in vc]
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
            "delta_vs_64d_rollout": float(np.mean(d_64r)),
            "delta_vs_64d_tf": float(np.mean(d_64t)),
            "collapse_lt_m20": collapse,
            "windows": w_vals,
        }

        def fmt(v):
            return f"{v:.2f}" if v is not None else "—"

        lines.append(
            f"| {m} | {j_m:.2f} | {f_m:.2f} | **{jf_m:.2f}** | "
            f"{np.mean(d_t):+.2f} | {np.mean(d_64r):+.2f} | {np.mean(d_64t):+.2f} | "
            f"{fmt(w_vals['w1_6'])} | {fmt(w_vals['w7_16'])} | {fmt(w_vals['w17_100'])} | {fmt(w_vals['w101p'])} | "
            f"{collapse}/{len(vc)} |"
        )

    out_prefix = RUN_ROOT / f"summary_S2{target_key.replace('+', 'p')}_{dataset}"
    out_prefix.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    out_prefix.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines) + "\n", flush=True)


def run_eval(target_key: str, datasets: list, limit: int = 0):
    device = torch.device("cuda")
    pair = f"S->{target_key}"
    payload = torch.load(RUN_ROOT / "mappers_ieie_exact.pt", map_location="cpu", weights_only=False)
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

        for vi, vname in enumerate(vnames):
            video = Video(dataset, vname)
            for obj, start, end in video.objects():
                case_path = case_dir / f"{vname}_obj{obj}.json"
                if case_path.exists():
                    continue
                t0 = time.time()
                switch = start + int(0.5 * (end - start))
                if switch >= end:
                    continue

                s_scores, can_s, fuser_by_f, pix_start, prompt = rollout_source_with_hooks(
                    small, video, obj, start, end, switch, metrics
                )
                t_scores = rollout_target_native(target, video, obj, start, end, metrics)
                canonicals, fuser_diff = build_canonicals(
                    small, target, can_s, fuser_by_f, pix_start, prompt, payload, target_key, device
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

                def gjf(m):
                    v = methods_out[m]["all"]["JF"]
                    return f"{v:5.1f}" if v is not None else "  —  "

                print(
                    f"[{pair} {dataset} {vi+1:02d}/{len(vnames)}] {vname}:obj{obj} ({rec['elapsed_sec']:.1f}s) | "
                    f"T={gjf('target_native')} | 64r={gjf('mem_64d_rollout')} | 64t={gjf('mem_64d_tf')} | "
                    f"N192={gjf('null_192d')} | F256={gjf('fuser_256d_all')} | F256c={gjf('fuser_256d_cond')} | Pix={gjf('pix_256d_cond_me')}",
                    flush=True,
                )
                gc.collect()
                torch.cuda.empty_cache()

        summarize_dataset(case_dir, target_key, dataset)


def _measure_gpu_op(fn, device: torch.device, warmup: int = 2, repeats: int = 5):
    """전환 시간(ms)과 추가 피크 GPU 메모리(MiB)를 CUDA 동기화 기반으로 정밀 측정."""
    for _ in range(warmup):
        out = fn()
        del out
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    times_ms = []
    peak_deltas_mib = []
    for _ in range(repeats):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        base_alloc = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        peak_alloc = torch.cuda.max_memory_allocated(device)
        del out
        times_ms.append(dt_ms)
        peak_deltas_mib.append((peak_alloc - base_alloc) / (1024.0 * 1024.0))

    return {
        "time_ms_median": float(np.median(times_ms)),
        "time_ms_mean": float(np.mean(times_ms)),
        "time_ms_std": float(np.std(times_ms)),
        "add_gpu_mib_median": float(np.median(peak_deltas_mib)),
        "add_gpu_mib_max": float(np.max(peak_deltas_mib)),
    }


def run_benchmark_cost(target_key: str, datasets: list, n_videos: int = 5):
    """전자공학회 논문 그림 2 형식: 방법별 전환 시간(ms) + 추가 GPU 메모리(MiB) + 상태 크기(MB) 측정."""
    device = torch.device("cuda")
    pair = f"S->{target_key}"
    payload = torch.load(RUN_ROOT / "mappers_ieie_exact.pt", map_location="cpu", weights_only=False)
    mp = payload["pairs"][pair]
    Vn = payload["S_V_null"].to(device)
    s_no_obj = payload["no_obj_embed_spatial"]["S"].to(device).view(1, 64, 1, 1)
    t_no_obj = payload["no_obj_embed_spatial"][target_key].to(device).view(1, 64, 1, 1)
    Wmr, bmr = mp["W_mem_rollout"].to(device), mp["b_mem_rollout"].to(device)
    Wn, bn = mp["W_null"].to(device), mp["b_null"].to(device)
    Wf, bf = mp["W_fuser"].to(device), mp["b_fuser"].to(device)
    Wp, bp = mp["W_pix"].to(device), mp["b_pix"].to(device)
    Wptr, bptr = mp["W_ptr"].to(device), mp["b_ptr"].to(device)

    s_cfg, s_ckpt = MODELS["S"]
    t_cfg, t_ckpt = MODELS[target_key]
    small = build_sam2_video_predictor(s_cfg, str(s_ckpt), device=device)
    target = build_sam2_video_predictor(t_cfg, str(t_ckpt), device=device)
    small.eval()
    target.eval()
    metrics, _ = load_official_metrics()

    cost_report = {"pair": pair, "device": torch.cuda.get_device_name(device), "datasets": {}}

    for ds in datasets:
        vnames = list_dataset_videos(ds)[:n_videos]
        per_vid = []
        for vn in vnames:
            video = Video(ds, vn)
            obj, start, end = video.objects()[0]
            switch = start + int(0.5 * (end - start))
            # Source rollout to switch (captures active canonical state, fuser_by_f, pix_start, last_vis mask)
            frames_s = Frames(video, small.image_size)
            state_s = fresh(small, frames_s)
            prompt = video.labels(start)[0] == obj
            last_fuser, last_pix = [None], [None]
            h1 = small.memory_encoder.fuser.register_forward_hook(lambda m, i, o: last_fuser.__setitem__(0, o.detach().cpu().bfloat16()))
            h2 = small.memory_encoder.register_forward_pre_hook(lambda m, i: last_pix.__setitem__(0, i[0].detach().cpu().bfloat16()))
            fuser_by_f = {}
            pix_start = None
            last_vis = (start, prompt)
            can_s = None
            try:
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    small.add_new_mask(state_s, frame_idx=start, obj_id=1, mask=torch.as_tensor(prompt, dtype=torch.bool))
                    for frame, ids, logits in small.propagate_in_video(state_s, start_frame_idx=start, max_frame_num_to_track=switch - start):
                        if last_fuser[0] is not None:
                            fuser_by_f[frame] = last_fuser[0]
                        if frame == start and last_pix[0] is not None:
                            pix_start = last_pix[0]
                        mask = (logits[0, 0] > 0).cpu().numpy()
                        mem_d = state_s["output_dict_per_obj"][0]
                        ent = mem_d["non_cond_frame_outputs"].get(frame) or mem_d["cond_frame_outputs"].get(frame)
                        if ent is not None and float(ent["object_score_logits"].max()) > 0 and mask.any():
                            last_vis = (frame, mask)
                        if frame == switch:
                            can_s = active_state(canonicalize_sam2_inference_state(state_s, switch_frame=frame, strict=True))
                        for old_f in list(fuser_by_f):
                            if old_f != start and old_f < frame - 17:
                                del fuser_by_f[old_f]
                        st_nc = mem_d["non_cond_frame_outputs"]
                        for old in [f for f in st_nc if f < frame - 17]:
                            del st_nc[old]
            finally:
                h1.remove()
                h2.remove()

            K = can_s.spatial_memory.shape[2]
            cond_cpu = can_s.is_conditioning[0, 0]
            valid_cpu = can_s.validity[0, 0]
            fidxs = can_s.frame_indices[0, 0].tolist()
            pres_cpu = can_s.presence_logits[0, 0].reshape(-1)
            ci = torch.where(cond_cpu & valid_cpu)[0].tolist()[0]
            fuser_cpu = torch.zeros((K, 256, 64, 64), dtype=torch.bfloat16)
            for k, f in enumerate(fidxs):
                if valid_cpu[k] and f in fuser_by_f:
                    fuser_cpu[k] = fuser_by_f[f][0]
            frames_t = Frames(video, target.image_size)
            mask_1024_cpu = F.interpolate(
                torch.from_numpy(prompt.astype(np.float32)).unsqueeze(0).unsqueeze(0), size=(1024, 1024), mode="nearest"
            )

            # Define timed handoff callables (transfer + translate + inject into fresh target state)
            def _inject(sp_t, ptr_t):
                c = can_s.with_continuous(
                    spatial_memory=sp_t[None, None].bfloat16().cpu(),
                    object_pointer=ptr_t[None, None].float().cpu(),
                    presence_logits=can_s.presence_logits.clone(),
                    positional_information={"policy": "regenerate_at_target"},
                )
                st = fresh(target, frames_t)
                inject_sam2_canonical_state(c, predictor=target, inference_state=st)
                return st

            def op_direct():
                st = fresh(target, frames_t)
                c = can_s.with_continuous(
                    spatial_memory=can_s.spatial_memory.clone(),
                    object_pointer=can_s.object_pointer.clone(),
                    presence_logits=can_s.presence_logits.clone(),
                    positional_information={"policy": "regenerate_at_target"},
                )
                inject_sam2_canonical_state(c, predictor=target, inference_state=st)
                return st

            def op_mem_64d():
                with torch.inference_mode():
                    x = can_s.spatial_memory[0, 0].to(device).float()
                    p = can_s.object_pointer[0, 0].to(device).float()
                    sp = apply_linear_spatial(x, Wmr, bmr)
                    pt = p @ Wptr + bptr
                    return _inject(sp, pt)

            def op_null_192d():
                with torch.inference_mode():
                    fu = fuser_cpu.to(device).float()
                    p = can_s.object_pointer[0, 0].to(device).float()
                    occ = (~cond_cpu.to(device)) & valid_cpu.to(device) & (pres_cpu.to(device) <= 0.0)
                    ff = fu.permute(0, 2, 3, 1).reshape(-1, 256)
                    sp = ((ff @ Vn) @ Wn + bn).reshape(K, 64, 64, 64).permute(0, 3, 1, 2).contiguous()
                    if occ.any():
                        sp[occ] = sp[occ] + t_no_obj
                    pt = p @ Wptr + bptr
                    return _inject(sp, pt)

            def op_fuser_256d_all():
                with torch.inference_mode():
                    fu = fuser_cpu.to(device).float()
                    p = can_s.object_pointer[0, 0].to(device).float()
                    occ = (~cond_cpu.to(device)) & valid_cpu.to(device) & (pres_cpu.to(device) <= 0.0)
                    ff = fu.permute(0, 2, 3, 1).reshape(-1, 256)
                    sp = (ff @ Wf + bf).reshape(K, 64, 64, 64).permute(0, 3, 1, 2).contiguous()
                    if occ.any():
                        sp[occ] = sp[occ] + t_no_obj
                    pt = p @ Wptr + bptr
                    return _inject(sp, pt)

            def op_fuser_256d_cond():
                with torch.inference_mode():
                    x = can_s.spatial_memory[0, 0].to(device).float()
                    fu_c = fuser_cpu[ci : ci + 1].to(device).float()
                    p = can_s.object_pointer[0, 0].to(device).float()
                    sp = apply_linear_spatial(x, Wmr, bmr)
                    sp[ci] = apply_linear_spatial(fu_c, Wf, bf)[0]
                    pt = p @ Wptr + bptr
                    return _inject(sp, pt)

            def op_pix_256d_cond_me():
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    x = can_s.spatial_memory[0, 0].to(device).float()
                    p = can_s.object_pointer[0, 0].to(device).float()
                    sp = apply_linear_spatial(x, Wmr, bmr)
                    pf_s = pix_start[0].to(device).float().permute(1, 2, 0).reshape(-1, 256)
                    pf_t = (pf_s @ Wp + bp).reshape(64, 64, 256).permute(2, 0, 1).unsqueeze(0)
                    m_in = torch.sigmoid(mask_1024_cpu.to(device) * 20.0 - 10.0) * 20.0 - 10.0
                    mo = target.memory_encoder(pf_t, m_in, skip_mask_sigmoid=True)
                    sp[ci] = mo["vision_features"][0].float()
                    pt = p @ Wptr + bptr
                    return _inject(sp, pt)

            def op_olv():
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    st = fresh(target, Frames(video, target.image_size))
                    target.add_new_mask(st, frame_idx=start, obj_id=1, mask=torch.as_tensor(prompt, dtype=torch.bool))
                    lv_f, lv_m = last_vis
                    if lv_f != start:
                        target.add_new_mask(st, frame_idx=lv_f, obj_id=1, mask=torch.as_tensor(lv_m, dtype=torch.bool))
                    target.propagate_in_video_preflight(st)
                    return st

            def op_full_replay():
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    st = fresh(target, Frames(video, target.image_size))
                    target.add_new_mask(st, frame_idx=start, obj_id=1, mask=torch.as_tensor(prompt, dtype=torch.bool))
                    for fr, _, _ in target.propagate_in_video(st, start_frame_idx=start, max_frame_num_to_track=switch - start):
                        st_nc = st["output_dict_per_obj"][0]["non_cond_frame_outputs"]
                        for old in [f for f in st_nc if f < fr - 17]:
                            del st_nc[old]
                    return st

            res_v = {
                "video": vn,
                "switch": switch,
                "end": end,
                "K_slots": K,
                "direct": _measure_gpu_op(op_direct, device),
                "mem_64d": _measure_gpu_op(op_mem_64d, device),
                "null_192d": _measure_gpu_op(op_null_192d, device),
                "fuser_256d_cond": _measure_gpu_op(op_fuser_256d_cond, device),
                "fuser_256d_all": _measure_gpu_op(op_fuser_256d_all, device),
                "pix_256d_cond_me": _measure_gpu_op(op_pix_256d_cond_me, device),
                "olv": _measure_gpu_op(op_olv, device, warmup=1, repeats=3),
                "full_replay": _measure_gpu_op(op_full_replay, device, warmup=0, repeats=1),
            }
            per_vid.append(res_v)
            print(
                f"  [COST {pair} {ds}] {vn} (sw={switch}): 64D={res_v['mem_64d']['time_ms_median']:.2f}ms/{res_v['mem_64d']['add_gpu_mib_median']:.1f}MiB | "
                f"F256c={res_v['fuser_256d_cond']['time_ms_median']:.2f}ms/{res_v['fuser_256d_cond']['add_gpu_mib_median']:.1f}MiB | "
                f"F256all={res_v['fuser_256d_all']['time_ms_median']:.2f}ms/{res_v['fuser_256d_all']['add_gpu_mib_median']:.1f}MiB | "
                f"OLV={res_v['olv']['time_ms_median']:.1f}ms/{res_v['olv']['add_gpu_mib_median']:.1f}MiB | "
                f"Replay={res_v['full_replay']['time_ms_median']:.0f}ms/{res_v['full_replay']['add_gpu_mib_median']:.1f}MiB",
                flush=True,
            )

        # Aggregate across videos
        m_list = ["direct", "mem_64d", "null_192d", "fuser_256d_cond", "fuser_256d_all", "pix_256d_cond_me", "olv", "full_replay"]
        # Transfer state payload sizes (7 spatial slots + 16 pointers; bf16 spatial, fp32 pointer)
        # 1 spatial 64D slot = 64*64*64*2B = 0.50 MiB; 1 spatial 256D slot = 2.00 MiB; 16 ptrs = 16*256*4B = 0.016 MiB
        state_mib = {
            "direct": 7 * 0.5 + 0.016,
            "mem_64d": 7 * 0.5 + 0.016,
            "null_192d": 7 * 1.5 + 0.016,
            "fuser_256d_cond": 1 * 2.0 + 6 * 0.5 + 0.016,
            "fuser_256d_all": 7 * 2.0 + 0.016,
            "pix_256d_cond_me": 1 * 2.0 + 6 * 0.5 + 0.016 + 0.125,  # +1024x1024 binary mask
            "olv": 0.5,
            "full_replay": 0.0,
        }
        mapper_params = {
            "direct": 0,
            "mem_64d": 64 * 64 + 64 + 256 * 256 + 256,
            "null_192d": 192 * 64 + 64 + 256 * 256 + 256,
            "fuser_256d_cond": 256 * 64 + 64 + 64 * 64 + 64 + 256 * 256 + 256,
            "fuser_256d_all": 256 * 64 + 64 + 256 * 256 + 256,
            "pix_256d_cond_me": 256 * 256 + 256 + 64 * 64 + 64 + 256 * 256 + 256,
            "olv": 0,
            "full_replay": 0,
        }
        agg = {}
        lines = [
            f"# Switch Time & Additional GPU Memory: {pair} on {ds.upper()} (n={len(per_vid)} videos, 50% switch)",
            "",
            "| Method | Switch Time (ms) | Speedup vs OLV | Speedup vs Replay | Add GPU Mem (MiB) | State Size (MiB) | Mapper Params |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        olv_t = float(np.mean([v["olv"]["time_ms_median"] for v in per_vid]))
        rep_t = float(np.mean([v["full_replay"]["time_ms_median"] for v in per_vid]))
        for m in m_list:
            tm = float(np.mean([v[m]["time_ms_median"] for v in per_vid]))
            gm = float(np.mean([v[m]["add_gpu_mib_median"] for v in per_vid]))
            gm_max = float(np.max([v[m]["add_gpu_mib_max"] for v in per_vid]))
            agg[m] = {
                "switch_time_ms": tm,
                "speedup_vs_olv": olv_t / max(tm, 1e-6),
                "speedup_vs_replay": rep_t / max(tm, 1e-6),
                "add_gpu_mib_mean": gm,
                "add_gpu_mib_max": gm_max,
                "state_size_mib": state_mib[m],
                "mapper_params": mapper_params[m],
            }
            lines.append(
                f"| {m} | **{tm:.2f}** | {olv_t/max(tm,1e-6):.1f}× | {rep_t/max(tm,1e-6):.1f}× | "
                f"**{gm:.2f}** (max {gm_max:.2f}) | {state_mib[m]:.2f} | {mapper_params[m]:,} |"
            )

        cost_report["datasets"][ds] = {"per_video": per_vid, "summary": agg}
        out_md = RUN_ROOT / f"cost_S2{target_key.replace('+', 'p')}_{ds}.md"
        out_md.write_text("\n".join(lines) + "\n")
        print("\n" + "\n".join(lines) + "\n", flush=True)

    (RUN_ROOT / f"cost_S2{target_key.replace('+', 'p')}.json").write_text(json.dumps(cost_report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fit-rollout", "extract-gram", "solve", "eval", "benchmark-cost"], required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--target", choices=["B+", "L"], default="B+")
    parser.add_argument("--datasets", default="pumavos,vost")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.mode == "fit-rollout":
        run_fit_rollout()
    elif args.mode == "extract-gram":
        run_extract_gram(args.shard, args.shards)
    elif args.mode == "solve":
        run_solve(args.shards)
    elif args.mode == "benchmark-cost":
        run_benchmark_cost(args.target, [d.strip() for d in args.datasets.split(",") if d.strip()], n_videos=args.limit or 5)
    else:
        run_eval(args.target, [d.strip() for d in args.datasets.split(",") if d.strip()], args.limit)


if __name__ == "__main__":
    main()
