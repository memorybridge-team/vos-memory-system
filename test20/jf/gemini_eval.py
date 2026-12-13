#!/usr/bin/env python3
"""Run unseen_eval.py with one extra source, `gemini`: the unchanged Gemini design
(test20/sandbox_copy/translators/mscale_regime) loaded from runs/train/<dir>/best.pt.

The sandbox batch is rebuilt from the evaluator canonical source state exactly as
~/sandbox-build/build_sandbox.py and sandbox/data.py build it from the pair caches.
The model is called as sandbox.evaluate calls it: float32 inputs, no autocast.
"""
import os
import sys
from pathlib import Path

import torch

import jf_eval
import unseen_eval
from vos_memory_inspector.state_training.usage import MemoryPolicy, record_usage

RUN = Path(os.environ["GEMINI_RUN"])  # .../runs/train/<src>-to-<tgt>
_original = jf_eval.Sources.resolve
_model = {}


def gemini_batch(s, device):
    valid = s.validity[0, 0]
    sm, pm, _ = record_usage(s.frame_indices, s.is_conditioning, s.validity, s.switch_frame,
                             MemoryPolicy(num_maskmem=7, max_obj_ptrs=16))
    return dict(
        source_spatial=s.spatial_memory[0, 0].to(device).float()[None],
        source_pointer=s.object_pointer[0, 0].to(device).float()[None],
        source_presence_logit=s.presence_logits[0, 0, :, 0].to(device).float()[None],
        valid=valid.to(device)[None].clone(),
        is_conditioning=s.is_conditioning[0, 0].to(device)[None].clone(),
        frame_offset=(int(s.switch_frame) - s.frame_indices[0, 0].long()).to(device)[None],
        spatial_used=sm[0, 0].to(device)[None].clone(),
        pointer_used=pm[0, 0].to(device)[None].clone(),
    )


def resolve(self, name, s, t):
    if name != "gemini":
        return _original(self, name, s, t)
    if "m" not in _model:
        from translators.mscale_regime import build
        src, tgt = RUN.name.split("-to-")
        net = build((src, tgt))
        state = torch.load(RUN / "best.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(state["model"])
        _model["m"] = net.to(self.device).float().eval()
        print(f"gemini model {src}->{tgt} epoch {state["epoch"]}", flush=True)
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        a, b = _model["m"](gemini_batch(s, self.device))
    return a[0].float(), b[0].float()


jf_eval.Sources.resolve = resolve
if __name__ == "__main__":
    unseen_eval.main()
