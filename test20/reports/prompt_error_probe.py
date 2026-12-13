"""Diagnose translated prompt memory against the original Small-to-Large evaluator."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from small_to_large_state_ablation import CASES, DATASETS, CaseSources, check_score, load_predictor
from jf_eval import Sources, assemble
from unseen_eval import Video, continuations, rollout, summarize
from vos_memory_inspector.vos_metrics import load_official_metrics


def variants(source, target, backend, mask, start):
    translated = assemble("translator", ("tf",) * 4, CaseSources(backend), source, target)
    cond = translated.is_conditioning[0, 0]
    assert translated.frame_indices[0, 0, cond].tolist() == [start]
    base = target.spatial_memory[0, 0, cond].float()
    residual = translated.spatial_memory[0, 0, cond].float() - base
    coverage = F.interpolate(torch.from_numpy(mask.copy())[None, None].float(),
                             size=base.shape[-2:], mode="area")
    # Include mixed boundary cells with at least one foreground pixel.
    inside = coverage > 0
    assert inside.any() and (~inside).any()
    tensors = {
        "native_prompt": base,
        "repair_object_cells": torch.where(inside, base, base + residual),
        "repair_background_cells": torch.where(inside, base + residual, base),
        "shift_error": base + torch.roll(residual, (32, 32), dims=(-2, -1)),
    }
    states = [("translator", translated, [])]
    energy = residual.square()
    for key, value in tensors.items():
        spatial = translated.spatial_memory.clone()
        spatial[0, 0, cond] = value.to(spatial.dtype)
        states.append((key, replace(translated, spatial_memory=spatial), []))
    states.append(("native", target, []))
    energy_ratio = ((tensors["shift_error"].to(torch.bfloat16).float()-base).square().sum()/energy.sum()).item()
    return states, dict(object_cell_fraction=inside.float().mean().item(),
                        object_error_fraction=((energy*inside).sum()/energy.sum()).item(),
                        shifted_energy_ratio=energy_ratio)


def measure(ref, dataset, small, large, sources, metrics, inspect_gate=False):
    obj, start, end = ref["object"], ref["start"], ref["end"]
    old = ref["switches"]["50"]
    switch = old["switch"]
    video = Video(dataset, ref["video"])
    ss, s, _ = rollout(small, video, obj, start, end, {switch}, metrics)
    tt, t, _ = rollout(large, video, obj, start, end, {switch}, metrics)
    s, t = s[switch], t[switch]
    for field in ("validity", "frame_indices", "is_conditioning"):
        assert torch.equal(getattr(s, field), getattr(t, field))
    labels, void = video.labels(start)
    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        states, energy = variants(s, t, sources, (labels == obj) & ~void, start)
    if inspect_gate:
        states = [s for s in states if s[0] in ("translator", "native_prompt", "native")]
    observed = []
    logits = {}
    def capture(method, state, frame, mask):
        if inspect_gate:
            output = state["output_dict_per_obj"][0]["non_cond_frame_outputs"][frame]
            logits.setdefault(method, {})[frame] = float(output["object_score_logits"].item())
        if method != "translator":
            return
        item = video.labels(frame)
        if item is None:
            return
        gt, void = item
        visible = (gt == obj) & ~void
        if not visible.any():
            return
        pred = mask & ~void
        overlap = int((visible & pred).sum())
        observed.append([frame, int(visible.sum()), int(pred.sum()), overlap,
                         int((pred & (gt != 0) & (gt != obj)).sum())])
    out = continuations(large, video, states, switch, obj, end, metrics, after=capture)
    out.update(small=ss, large=tt)
    frames = list(range(switch+1,end+1))
    scores = {k:summarize(v,frames) for k,v in out.items()}
    for method, baseline in (("small","small"),("large","base"),("translator","transformer"),("native","base")):
        check_score(method,scores[method],old[baseline])
    assert all(v['n']==len(observed) for v in scores.values())
    return dict(dataset=dataset, video=ref['video'], object=obj, switch=switch, energy=energy,
                scores=scores, counts_columns=['frame','gt_px','pred_px','intersection_px','other_labeled_object_px'],
                translator_visible_frames=observed, presence_logits=logits)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--vlog-gate", action="store_true")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.cuda.set_per_process_memory_fraction(.90)
    small, large = load_predictor("small","s"), load_predictor("large","l")
    sources = Sources(torch.device("cuda"))
    metrics, reason = load_official_metrics()
    if metrics is None:
        raise RuntimeError(reason)
    for cohort, cases in CASES.items():
        for name, obj in cases:
            if args.vlog_gate and (name, obj) != ("vlog", 2):
                continue
            path = args.output / f"{cohort}-{name}_{obj}.json"
            if path.exists():
                continue
            ref = args.reference / cohort / "small-to-large/cases" / f"{name}_{obj}.json"
            print("Starting",name,obj,flush=True)
            row = measure(json.loads(ref.read_text()),DATASETS[cohort],small,large,sources,metrics,args.vlog_gate)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(row))
            tmp.replace(path)
            print(name,{k:round(100*v['JF'],2) for k,v in row['scores'].items()},flush=True)


if __name__ == "__main__":
    main()
