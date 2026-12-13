"""Reference translators that learn nothing. Usable as factories:

    python -m sandbox.evaluate --direction tiny:large --factory sandbox.baselines:copy
"""
import torch

from .data import DATA
import json


class Copy(torch.nn.Module):
    """Hand the source state to the target unchanged."""

    def forward(self, batch):
        return batch['source_spatial'], batch['source_pointer']


class Zero(torch.nn.Module):
    def forward(self, batch):
        return torch.zeros_like(batch['source_spatial']), torch.zeros_like(batch['source_pointer'])


class TargetMean(torch.nn.Module):
    """Predict the target model's per-channel train mean everywhere."""

    def __init__(self, target, data_root=DATA):
        super().__init__()
        stats = json.loads((data_root / 'stats.json').read_text())['models'][target]
        self.register_buffer('sm', torch.tensor(stats['spatial_channel_mean']).view(64, 1, 1))
        self.register_buffer('pm', torch.tensor(stats['pointer_mean']))

    def forward(self, batch):
        n, k = batch['valid'].shape
        return self.sm.expand(n, k, 64, 64, 64).clone(), self.pm.expand(n, k, 256).clone()


def copy(direction):
    return Copy()


def zero(direction):
    return Zero()


def target_mean(direction):
    return TargetMean(direction[1])
