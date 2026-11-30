"""Pointwise Cutie FIFO translator. All runtime inputs come from the Small bank."""
import torch
from torch import nn

WIDTH = 64 + 1 + 256


class MemoryTranslator(nn.Module):
    def __init__(self):
        super().__init__()
        for name in ("source_mean", "target_mean", "source_scale", "target_scale"):
            self.register_buffer(name, torch.ones(WIDTH) if name.endswith("scale") else torch.zeros(WIDTH))
        self.address = nn.Sequential(nn.Linear(65, 192), nn.GELU(), nn.Linear(192, 65))
        self.value = nn.Sequential(nn.Linear(WIDTH, 512), nn.GELU(), nn.Linear(512, 256))

    def forward(self, rows):
        x = (rows - self.source_mean) / self.source_scale
        return torch.cat((self.address(x[..., :65]), self.value(x)), dim=-1)

    @torch.no_grad()
    def translate_bank(self, bank):
        if bank.save_selection or bank.save_usage:
            raise ValueError("This model was trained for FIFO working memory")
        for bucket, objects in bank.buckets.items():
            k = bank.k[bucket].transpose(1, 2)
            s = bank.s[bucket].transpose(1, 2).log()
            address = torch.cat((k, s), dim=-1)
            x = (address - self.source_mean[:65]) / self.source_scale[:65]
            pred = self.address(x) * self.target_scale[:65] + self.target_mean[:65]
            bank.k[bucket] = pred[..., :64].transpose(1, 2).contiguous()
            bank.s[bucket] = pred[..., 64:].clamp(0, 15).exp().transpose(1, 2).contiguous()
            for obj in objects:
                rows = torch.cat((address, bank.v[obj].transpose(1, 2)), dim=-1)
                v = self.value((rows - self.source_mean) / self.source_scale)
                bank.v[obj] = (v * self.target_scale[65:] + self.target_mean[65:]).transpose(1, 2).contiguous()
