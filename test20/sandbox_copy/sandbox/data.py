"""Case-level loader for paired SAM2.1 memory states.

A case is one video, one object and one switch frame. For a direction
(source -> target) a batch holds every record of each case, padded to the
largest record count in the batch.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
MODELS = ('tiny', 'small', 'base_plus', 'large')
DIRECTIONS = (('tiny', 'small'), ('tiny', 'base_plus'), ('tiny', 'large'),
              ('small', 'base_plus'), ('small', 'large'), ('base_plus', 'large'))


def parse_direction(text: str) -> tuple[str, str]:
    """'tiny:large' or 'tiny->large' -> ('tiny', 'large')."""
    a, b = text.replace('->', ':').split(':')
    if (a, b) not in DIRECTIONS:
        raise ValueError(f'unknown direction {text!r}; choose from {DIRECTIONS}')
    return a, b


def read_manifest(data_root: Path = DATA) -> list[dict]:
    with open(data_root / 'manifest.jsonl') as f:
        return [json.loads(line) for line in f]


def cases(split: str, data_root: Path = DATA) -> list[dict]:
    """split: 'train', 'dev', 'mini_train', 'mini_dev', 'dev_select' or 'dev_confirm'."""
    manifest = read_manifest(data_root)
    if split in ('train', 'dev'):
        return [c for c in manifest if c['split'] == split]
    path = data_root / 'splits' / f'{split}.txt'
    if not path.exists():  # dev_select, dev_confirm
        path = Path(__file__).resolve().parent / 'splits' / f'{split}.txt'
    keys = set(path.read_text().split())
    return [c for c in manifest if c['key'] in keys]


def scales(data_root: Path = DATA) -> dict:
    """Target RMS over valid train records, per model: {'large': {'spatial': s, 'pointer': p}, ...}."""
    return json.loads((data_root / 'stats.json').read_text())['normalization_scales']


def load_state(model: str, key: str, data_root: Path = DATA) -> dict:
    return torch.load(data_root / 'states' / model / f'{key}.pt', map_location='cpu', weights_only=True)


class PairDataset(Dataset):
    def __init__(self, direction, split, data_root: Path = DATA):
        self.source, self.target = direction if isinstance(direction, tuple) else parse_direction(direction)
        self.data_root = Path(data_root)
        self.items = cases(split, self.data_root)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        c = self.items[i]
        s = load_state(self.source, c['key'], self.data_root)
        t = load_state(self.target, c['key'], self.data_root)
        frame = torch.tensor(c['frame_index'])
        return dict(
            key=c['key'],
            source_spatial=s['spatial'], source_pointer=s['pointer'], source_presence_logit=s['presence_logit'],
            target_spatial=t['spatial'], target_pointer=t['pointer'], target_presence_logit=t['presence_logit'],
            valid=torch.tensor(c['valid']),
            is_conditioning=torch.tensor(c['is_conditioning']),
            frame_offset=c['switch_frame'] - frame,   # 0 = the switch frame itself
            spatial_used=torch.tensor(c['spatial_used']),
            pointer_used=torch.tensor(c['pointer_used']),
        )


def pad_collate(rows: list[dict]) -> dict:
    """Stack cases, padding the record axis K. Padding has valid=False."""
    k = max(r['valid'].numel() for r in rows)
    out = {'key': [r['key'] for r in rows]}
    for name, value in rows[0].items():
        if name == 'key':
            continue
        shape = (len(rows), k, *value.shape[1:])
        buf = torch.zeros(shape, dtype=value.dtype)
        for i, r in enumerate(rows):
            buf[i, :r[name].shape[0]] = r[name]
        out[name] = buf
    return out


def loader(direction, split, batch_size=8, shuffle=False, workers=8, data_root: Path = DATA, seed=0):
    ds = PairDataset(direction, split, data_root)
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers, collate_fn=pad_collate,
                      pin_memory=True, persistent_workers=workers > 0, generator=g)


def to_device(batch: dict, device) -> dict:
    """Move tensors; spatial memory goes from bfloat16 storage to float32."""
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            v = v.to(device, non_blocking=True)
            if v.dtype == torch.bfloat16:
                v = v.float()
        out[k] = v
    return out
