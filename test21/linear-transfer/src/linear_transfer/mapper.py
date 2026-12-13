"""FP32 mapper artifacts, with explicit fit-method and matrix orientation."""
from pathlib import Path
import copy

import numpy as np
import torch
from torch import nn

from .common import save_torch
from .regression import Affine

SCHEMA = "linear_transfer.affine.v1"


class StateMapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature = nn.Linear(64, 64)
        self.pointer = nn.Linear(256, 256)
        self.output_dtype = "source"
        with torch.no_grad():
            for layer in (self.feature, self.pointer):
                layer.weight.copy_(torch.eye(layer.in_features))
                layer.bias.zero_()

    def translate_tensors(self, spatial, pointer):
        a = self.feature(spatial.float().movedim(-3, -1)).movedim(-1, -3)
        b = self.pointer(pointer.float())
        return a.to(spatial.dtype), b.to(pointer.dtype)

    def translate(self, source):
        """Copy metadata, preserve padding, and request target position assembly."""
        source.validate()
        spatial, pointer = source.spatial_memory.clone(), source.object_pointer.clone()
        valid = source.validity
        with torch.no_grad():
            a, b = self.translate_tensors(spatial[valid], pointer[valid])
        spatial[valid], pointer[valid] = a, b
        output = copy.deepcopy(source)
        output.spatial_memory, output.object_pointer = spatial, pointer
        output.positional_information = {"policy": "regenerate_at_target"}
        output.metadata["translation"] = dict(translator="linear_transfer", fit_online=False)
        return output.validate()

    @classmethod
    def from_maps(cls, maps):
        model = cls()
        with torch.no_grad():
            for head, layer in (("spatial", model.feature), ("pointer", model.pointer)):
                layer.weight.copy_(maps[head].weight.T.float())
                layer.bias.copy_(maps[head].bias.float())
        return model.eval()

    def maps(self):
        return {head: Affine(layer.weight.detach().T.clone(), layer.bias.detach().clone(), {})
                for head, layer in (("spatial", self.feature), ("pointer", self.pointer))}


def export(path, maps, *, method, fingerprint, metadata, optimizer_steps=0):
    if method not in ("closed_form_ols", "closed_form_ridge", "adamw"):
        raise ValueError("unknown fit method")
    if (method.startswith("closed_form") and optimizer_steps != 0) or (method == "adamw" and optimizer_steps < 1):
        raise ValueError("fit method/optimizer steps mismatch")
    model = StateMapper.from_maps(maps)
    payload = dict(schema=SCHEMA, fit_method=method, optimizer_steps=optimizer_steps,
        data_fingerprint=fingerprint, metadata=metadata, state_dict=model.state_dict(),
        orientation="row_vectors: y=x@W+b; nn.Linear.weight=W.T", dtype="float32",
        handoff_dtype={"spatial": "bfloat16", "pointer": "float32"})
    save_torch(path, payload)
    arrays = {f"{h}_{key}": getattr(m, key).detach().float().numpy()
              for h, m in maps.items() for key in ("weight", "bias")}
    np.savez(Path(path).with_suffix(".npz"), **arrays)
    return payload


def load(path, expected_fingerprint=None):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema") != SCHEMA:
        raise ValueError("unknown mapper schema")
    if (payload.get("orientation") != "row_vectors: y=x@W+b; nn.Linear.weight=W.T" or
        payload.get("dtype") != "float32" or
        payload.get("handoff_dtype") != {"spatial": "bfloat16", "pointer": "float32"}):
        raise ValueError("mapper orientation/dtype contract mismatch")
    method, steps = payload.get("fit_method"), payload.get("optimizer_steps")
    if method not in ("closed_form_ols", "closed_form_ridge", "adamw"):
        raise ValueError("unknown fit method")
    if type(steps) is not int or (method.startswith("closed_form") and steps != 0) or (method == "adamw" and steps < 1):
        raise ValueError("invalid optimizer steps")
    if expected_fingerprint and payload["data_fingerprint"] != expected_fingerprint:
        raise ValueError("mapper was fit on different observations")
    model = StateMapper()
    for tensor in payload["state_dict"].values():
        if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise ValueError("mapper weights must be finite FP32")
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.eval(), payload
