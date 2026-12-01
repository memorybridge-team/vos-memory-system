"""Residual Cutie FIFO translator with separate address and object-value heads."""
import torch
from torch import nn

ADDRESS = 65
VALUE = 256
WIDTH = ADDRESS + VALUE
FIELDS = {"key": slice(0, 64), "log_shrinkage": slice(64, 65), "value": slice(65, WIDTH)}


class MemoryTranslator(nn.Module):
    def __init__(self):
        super().__init__()
        for side in ("source", "target"):
            self.register_buffer(f"{side}_mean", torch.zeros(WIDTH))
            self.register_buffer(f"{side}_scale", torch.ones(WIDTH))
        self.address = nn.Sequential(nn.Linear(ADDRESS, 192), nn.GELU(), nn.Linear(192, ADDRESS))
        self.value = nn.Sequential(nn.Linear(WIDTH, 512), nn.GELU(), nn.Linear(512, VALUE))
        for head in (self.address, self.value):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, rows):
        """Return residual predictions in standardized Base coordinates."""
        x = (rows - self.source_mean) / self.source_scale
        delta = torch.cat((self.address(x[..., :ADDRESS]), self.value(x)), dim=-1)
        return (rows - self.target_mean) / self.target_scale + delta

    @torch.no_grad()
    def translate_bank(self, bank):
        if bank.save_selection or bank.save_usage:
            raise ValueError("This translator expects FIFO working memory")
        for bucket, objects in bank.buckets.items():
            k = bank.k[bucket].transpose(1, 2)
            s = bank.s[bucket].transpose(1, 2).log()
            address = torch.cat((k, s), dim=-1)
            x = (address - self.source_mean[:ADDRESS]) / self.source_scale[:ADDRESS]
            new = address + self.address(x) * self.target_scale[:ADDRESS]
            bank.k[bucket] = new[..., :64].transpose(1, 2).contiguous()
            bank.s[bucket] = new[..., 64:].clamp(0, 15).exp().transpose(1, 2).contiguous()
            for obj in objects:
                old = bank.v[obj].transpose(1, 2)
                rows = torch.cat((address, old), dim=-1)
                delta = self.value((rows - self.source_mean) / self.source_scale)
                bank.v[obj] = (old + delta * self.target_scale[ADDRESS:]).transpose(1, 2).contiguous()
