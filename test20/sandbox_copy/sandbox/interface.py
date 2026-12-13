"""The contract every translator design must follow.

A design is a module `translators/<name>/__init__.py` (or any importable module)
that exposes

    build(direction: tuple[str, str]) -> Translator

`Translator` is a torch.nn.Module whose forward takes the batch dict produced by
`sandbox.data.loader` (after `sandbox.data.to_device`) and returns

    spatial: float tensor [N, K, 64, 64, 64]   translated memory features
    pointer: float tensor [N, K, 256]          translated object pointers

Inputs the forward may read (N cases, K records, padding has valid=False):

    source_spatial          [N,K,64,64,64] float32
    source_pointer          [N,K,256]      float32
    source_presence_logit   [N,K]          float32  (source's object-presence score per record)
    valid                   [N,K]          bool
    is_conditioning         [N,K]          bool     (prompted frame record)
    frame_offset            [N,K]          int64    (switch_frame - frame_index, 0 = switch frame)
    spatial_used            [N,K]          bool     (target reads this record's spatial memory at switch+1)
    pointer_used            [N,K]          bool     (target reads this record's pointer at switch+1)

Only these eight inputs reach the model; targets and the case key are not
passed (`sandbox.interface.strip_targets`, used by the train and evaluate
scripts). The masks are copies, so changing them does not change scoring.

Values at padded positions are ignored. One module per direction or one shared
module conditioned on `direction` are both allowed.
"""
from __future__ import annotations

import importlib

import torch


INPUTS = ('source_spatial', 'source_pointer', 'source_presence_logit', 'valid', 'is_conditioning',
          'frame_offset', 'spatial_used', 'pointer_used')


def strip_targets(batch: dict) -> dict:
    return {k: (batch[k] if k in ('source_spatial', 'source_pointer') else batch[k].clone()) for k in INPUTS}


def build(factory: str, direction: tuple[str, str]) -> torch.nn.Module:
    """factory: 'translators.my_design' or 'translators.my_design:build'."""
    module, _, name = factory.partition(':')
    fn = getattr(importlib.import_module(module), name or 'build')
    model = fn(direction)
    if not isinstance(model, torch.nn.Module):
        raise TypeError('build() must return a torch.nn.Module')
    return model


def check_output(spatial: torch.Tensor, pointer: torch.Tensor, batch: dict) -> None:
    n, k = batch['valid'].shape
    if tuple(spatial.shape) != (n, k, 64, 64, 64) or tuple(pointer.shape) != (n, k, 256):
        raise ValueError(f'bad output shapes {tuple(spatial.shape)} {tuple(pointer.shape)}')
    if not (spatial.is_floating_point() and pointer.is_floating_point()):
        raise TypeError('outputs must be floating point')
