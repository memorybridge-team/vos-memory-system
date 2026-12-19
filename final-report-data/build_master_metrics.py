#!/usr/bin/env python3
"""Aggregate exact verified metrics from raw JSON/CSV artifacts across vos-memory-system."""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def jload(rel: str):
    with open(ROOT / rel, encoding="utf-8") as f:
        return json.load(f)


def build() -> dict:
    out: dict = {
        "schema": "vos_memory_system.master_metrics.v1",
        "generated_from_repo": True,
    }

    # 1. Standard IEIE Split
    ieie = jload("ieie-split/ieie_split.json")
    split_counts = {}
    for role, ds_map in ieie.get("videos", {}).items():
        if isinstance(ds_map, dict):
            split_counts[role] = {ds: len(vids) for ds, vids in ds_map.items()}
    out["ieie_split"] = {
        "video_counts": split_counts,
        "meta": {k: v for k, v in ieie.items() if k not in ("videos", "cases", "mose_unused")},
    }

    # 2. Canonical State Inventory (test27)
    inv = jload("test27-state-collection/states/state_inventory_counts.json")
    out["state_collection_test27"] = {
        "counts_by_model": inv,
        "total_per_model": {m: sum(sum(sp.values()) for sp in dss.values()) for m, dss in inv.items()},
        "grand_total_states": sum(sum(sum(sp.values()) for sp in dss.values()) for dss in inv.values()),
    }

    # 3. Design Check (test26)
    dc_out = {}
    for tag, rel in [
        ("trainable_linear", "test26-design-check/results/results.json"),
        ("frozen_linear", "test26-design-check/results_frozen_linear/results.json"),
    ]:
        dc = jload(rel)
        pairs_summary = {}
        for pair, pv in dc["pairs"].items():
            sp_scale = pv["spatial_scale"]
            by_p = defaultdict(list)
            for r in pv["runs"]:
                by_p[r["preset"]].append(r)
            models = {}
            for preset, runs in by_p.items():
                models[preset] = {
                    "seeds": [r["seed"] for r in runs],
                    "spatial_r2_mean": sum(r["after"]["spatial_r2"] for r in runs) / len(runs),
                    "spatial_r2_seeds": [r["after"]["spatial_r2"] for r in runs],
                    "spatial_mse_over_scale_mean": sum(r["after"]["spatial_mse"] / sp_scale for r in runs) / len(runs),
                    "energy_ratio_mean": sum(r["after"]["energy_ratio"] for r in runs) / len(runs),
                    "std_ratio_median_mean": sum(r["after"]["std_ratio_median"] for r in runs) / len(runs),
                    "attn_over_stitched_rms_mean": sum(r["after"]["attn_over_stitched_rms"] for r in runs) / len(runs),
                    "ffn_over_stitched_rms_mean": sum(r["after"]["ffn_over_stitched_rms"] for r in runs) / len(runs),
                    "stitch_weight_drift_mean": sum(r["stitch_weight_drift"] for r in runs) / len(runs),
                }
            pairs_summary[pair] = {
                "spatial_scale": sp_scale,
                "identity_spatial_r2": pv["identity"]["spatial_r2"],
                "ridge_spatial_r2": pv["ridge"]["spatial_r2"],
                "ridge_spatial_mse_over_scale": pv["ridge"]["spatial_mse"] / sp_scale,
                "ridge_pointer_r2": pv["ridge"]["pointer_r2"],
                "ridge_energy_ratio": pv["ridge"]["energy_ratio"],
                "models": models,
            }
        dc_out[tag] = {"args": dc["args"], "pairs": pairs_summary}
    out["design_check_test26"] = dc_out

    # 4. Temporal Memory Reset (test25)
    tm_out = {}
    for sub in ["results", "results_final"]:
        rows = []
        with open(ROOT / f"test25-tm-reset/{sub}/summary.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["subset"] == "all_objects":
                    rows.append({
                        "dataset": row["dataset"],
                        "window": row["window"],
                        "n_objects": int(row["n_objects"]),
                        "n_videos": int(row["n_videos"]),
                        "JF_keep": float(row["JF_keep"]),
                        "JF_clear": float(row["JF_clear"]),
                        "dJF": float(row["dJF"]),
                        "dJF_sem": float(row["dJF_sem"]),
                        "frac_objs_worse": float(row["frac_objs_worse"]),
                        "frac_objs_better": float(row["frac_objs_better"]),
                    })
        tm_out[sub] = rows
    out["tm_reset_test25"] = tm_out

    # 5. Memory Resume & Switch Cost (test15)
    t15_acc = jload("test15/results/summary.json")
    t15_cost = jload("test15/results/cost_v2_summary.json")
    out["memory_resume_test15"] = {
        "accuracy_summary": t15_acc.get("combined", t15_acc),
        "cost_v2_summary_keys": list(t15_cost.keys()),
    }

    # 6. Refactored Small->Base+ & E2E FT (test22)
    t22_ridge = jload("test22/results/translator-refactor-20261112/ridge-state.json")
    t22_tf = jload("test22/results/translator-refactor-20261112/transformer-state.json")
    t22_e2e_tf = jload("test22/results/translator-refactor-20261112/e2e/e2e_tf_result.json")
    t22_e2e_tgt = jload("test22/results/translator-refactor-20261112/e2e/e2e_tf_tgt_result.json")
    out["translator_refactor_test22"] = {
        "ridge_validation_metrics": t22_ridge["metrics"],
        "transformer_validation_metrics": t22_tf["metrics"],
        "e2e_tf_best_cond_iou": t22_e2e_tf["best"],
        "e2e_tf_tgt_best_cond_iou": t22_e2e_tgt["best"],
        "jf_summary_text": (ROOT / "test22/results/translator-refactor-20261112/ft/jf_summary.txt").read_text(encoding="utf-8"),
    }

    # 7. Small -> Large 6-direction Transformer & Gemini & GT-Dice FT (test20)
    s6_jf = jload("test20/results/six_direction_jf_full/summary-full.json")
    s6_train = {}
    for d in ["tiny-to-small", "tiny-to-base_plus", "tiny-to-large", "small-to-base_plus", "small-to-large", "base_plus-to-large"]:
        ts = jload(f"test20/results/six_direction_training/{d}/training_summary.json")
        comp = jload(f"test20/results/six_direction_training/{d}/COMPLETE.json")
        sel = ts["selected_epoch"]
        ep = [h for h in ts["history"] if h["epoch"] == sel][0]
        s6_train[d] = {
            "last_epoch": comp["epoch"],
            "selected_epoch": sel,
            "stop_reason": comp["stop_reason"],
            "train_all": ep["train"]["all"],
            "val_all": ep["validation"]["all"],
            "val_conditioning": ep["validation"]["conditioning"],
            "val_nonconditioning": ep["validation"]["nonconditioning"],
        }
    out["six_dir_small_to_large_test20"] = {
        "training": s6_train,
        "jf_full": s6_jf,
        "gemini_compare": jload("test20/jf/final_compare.json"),
        "tiny_large_gt_dice": jload("test20/results/tiny_large_gt_dice/comparison.json"),
        "puma_large_self": jload("test20/results/puma_large_self/summary.json"),
    }

    # 8. Large -> Small 6-direction Transformer (test23, IEIE split)
    l2s_dirs = ["large-to-small", "large-to-base_plus", "base_plus-to-small", "large-to-tiny", "base_plus-to-tiny", "small-to-tiny"]
    l2s_out = {}
    for d in l2s_dirs:
        dn = d.replace("-", "_")
        ts = jload(f"test23/results/directions/{d}/training_summary.json")
        comp = jload(f"test23/results/directions/{d}/COMPLETE.json")
        summ = jload(f"test23/results/summary/{dn}_summary.json")
        idx_id = (ROOT / f"test23/results/directions/{d}/index_identity.txt").read_text(encoding="utf-8").strip()
        l2s_out[d] = {
            "last_epoch": comp["epoch"],
            "selected_epoch": ts["selected_epoch"],
            "selected_validation_loss": ts["selected_validation_loss"],
            "index_identity": idx_id,
            "eval_summary": summ,
        }
    out["six_dir_large_to_small_test23"] = l2s_out

    # 9. K/V Split, Prompt Compare, Prompt Restart, Switch Cost (test18)
    out["prompt_and_kv_test18"] = {
        "kv_split": jload("test18/results/kv_split/summary.json"),
        "prompt_compare": jload("test18/results/prompt_compare/summary.json"),
        "prompt_restart": jload("test18/results/prompt_restart/summary.json")["results"],
        "switch_cost": jload("test18/results/switch_cost/summary.json"),
    }

    # 10. Conditioning Objective Comparison & Attention Share (test19)
    out["conditioning_objectives_test19"] = {
        "summary": jload("test19/results/summary.json"),
        "attention_share_overall": {
            ds: jload("test19/results/attention_share/report.json")[ds]["overall"]
            for ds in ["paper-puma", "full-m3"]
        },
    }

    # 11. 192D Exact IEIE Split & Residual vs Direct MLP (test21)
    out["linear_and_192d_test21"] = {
        "ieie_exact_S2Bp_pumavos": jload("test21/theory-192d/results_ieie_exact/summary_S2Bp_pumavos.json"),
        "ieie_exact_S2Bp_vost": jload("test21/theory-192d/results_ieie_exact/summary_S2Bp_vost.json"),
        "ieie_exact_S2L_pumavos": jload("test21/theory-192d/results_ieie_exact/summary_S2L_pumavos.json"),
        "ieie_exact_S2L_vost": jload("test21/theory-192d/results_ieie_exact/summary_S2L_vost.json"),
        "residual_vs_mlp_puma": jload("test21/runs-summary/residual-vs-mlp-20261116/results/jf/puma-summary.json"),
        "residual_vs_mlp_m3": jload("test21/runs-summary/residual-vs-mlp-20261116/results/jf/m3-summary.json"),
    }

    return out


if __name__ == "__main__":
    data = build()
    out_path = ROOT / "final-report-data" / "master_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes), top keys: {list(data.keys())}")
