"""Minimal single-GPU training loop on the state loss. A starting point, not a recipe:
copy it into your design and change anything (loss, schedule, sampling, AMP, DDP).

    python -m sandbox.train --direction tiny:large --factory translators.my_design \
        --out experiments/my_design/tiny-large --epochs 10 --lr 3e-4

Writes <out>/last.pt, <out>/best.pt (lowest dev state loss) and <out>/history.json.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from . import data, interface
from .evaluate import evaluate
from .metric import loss_for_training


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--direction', required=True)
    ap.add_argument('--factory', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--train-split', default='train')
    ap.add_argument('--dev-split', default='dev')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--warmup-steps', type=int, default=500)
    ap.add_argument('--clip', type=float, default=1.0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--data-root', default=str(data.DATA))
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    direction = data.parse_direction(a.direction)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = interface.build(a.factory, direction).to(a.device)
    root = Path(a.data_root)
    scale = data.scales(root)[direction[1]]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    train_loader = data.loader(direction, a.train_split, a.batch_size, shuffle=True, workers=a.workers, data_root=root, seed=a.seed)
    total = a.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(a.warmup_steps, 1)) * 0.5 * (1 + math.cos(math.pi * min(s / total, 1.0))))
    history, best = [], math.inf
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, running, steps = time.time(), 0.0, 0
        for batch in train_loader:
            batch = data.to_device(batch, a.device)
            spatial, pointer = model(interface.strip_targets(batch))
            interface.check_output(spatial, pointer, batch)
            loss = loss_for_training(spatial, pointer, batch, scale)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
            sched.step()
            records = int(batch['valid'].sum())
            running += float(loss.detach()) * records
            steps += records
        dev = evaluate(model, direction, a.dev_split, a.batch_size, a.workers, a.device, root)
        row = dict(epoch=epoch, train_loss=running / max(steps, 1), dev=dev, seconds=time.time() - t0)
        history.append(row)
        state = dict(model=model.state_dict(), epoch=epoch, args=vars(a))
        torch.save(state, out / 'last.pt')
        if dev['all']['state_loss'] < best:
            best = dev['all']['state_loss']
            torch.save(state, out / 'best.pt')
        (out / 'history.json').write_text(json.dumps(history, indent=1))
        print(f"epoch {epoch} train {row['train_loss']:.5f} dev {dev['all']['state_loss']:.5f} "
              f"({row['seconds']:.0f}s)", flush=True)


if __name__ == '__main__':
    main()
