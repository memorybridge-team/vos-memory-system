"""Score a translator on a split with the state loss.

    python -m sandbox.evaluate --direction tiny:large --factory sandbox.baselines:copy
    python -m sandbox.evaluate --direction tiny:large --factory translators.my_design \
        --checkpoint experiments/run1/best.pt --split dev --out experiments/run1/dev.json
"""
import argparse
import json
import time
from pathlib import Path

import torch

from . import data, interface
from .metric import StateLoss


@torch.no_grad()
def evaluate(model, direction, split='dev', batch_size=8, workers=8, device='cuda', data_root=data.DATA):
    model.eval().to(device)
    cuda = torch.device(device).type == 'cuda'
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    scale = data.scales(data_root)[direction[1]]
    meter = StateLoss(scale)
    seconds, cases = 0.0, 0
    for batch in data.loader(direction, split, batch_size, workers=workers, data_root=data_root):
        batch = data.to_device(batch, device)
        if cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        spatial, pointer = model(interface.strip_targets(batch))
        if cuda:
            torch.cuda.synchronize(device)
        seconds += time.perf_counter() - t0
        cases += len(batch['key'])
        interface.check_output(spatial, pointer, batch)
        meter.add(spatial, pointer, batch)
    report = meter.report()
    report['_meta'] = dict(direction='->'.join(direction), split=split, cases=cases,
                           batch_size=batch_size,
                           translate_seconds_per_case=seconds / max(cases, 1),
                           peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                           parameters=sum(p.numel() for p in model.parameters()))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--direction', required=True)
    ap.add_argument('--factory', required=True)
    ap.add_argument('--checkpoint')
    ap.add_argument('--split', default='dev')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--data-root', default=str(data.DATA))
    ap.add_argument('--out')
    a = ap.parse_args()
    direction = data.parse_direction(a.direction)
    model = interface.build(a.factory, direction)
    if a.checkpoint:
        model.load_state_dict(torch.load(a.checkpoint, map_location='cpu', weights_only=True)['model'])
    report = evaluate(model, direction, a.split, a.batch_size, a.workers, a.device, Path(a.data_root))
    text = json.dumps(report, indent=1)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)


if __name__ == '__main__':
    main()
