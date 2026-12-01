"""Resume the signed epoch-40 run with early stopping on validation R²."""
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from build_manifest import HERE, digest, write_json
from fit import BATCH_PER_GPU, SEED, load_old, loss_parts, open_caches, q_score, save_model, validate
from translator import FIELDS, MemoryTranslator

OUTPUT = HERE / "continuation"
MAX_EPOCH = 120
PATIENCE = 15
MIN_DELTA = 0.0002
PARENT_LATEST = "6b54043efc76c8a9ab1474ae05dbfcc6511807cb415569f8ec2b7a7250391d1c"
PARENT_BEST = "471c3f9bc8de1f4f44e1e0611633fda9cdec755b4fa186b014d8ea411c2b087d"


def train_epoch(epoch, train, ddp, opt, rank, device):
    """Preserve epoch-specific video and token sampling from the original run."""
    model = ddp.module
    generator = torch.Generator().manual_seed(SEED + epoch)
    order = torch.randperm(len(train), generator=generator).tolist()
    world = dist.get_world_size()
    updates = math.ceil(len(order) / world)
    if len(order) % world:
        order.append(order[0])
    sampler = torch.Generator().manual_seed(SEED + 1000*epoch + rank)
    loss = torch.zeros(len(FIELDS), device=device)
    ddp.train()
    for i in order[rank::world]:
        x, y = train[i]
        idx = torch.randint(len(x), (BATCH_PER_GPU,), generator=sampler)
        source = x[idx].to(device=device, dtype=torch.float32)
        target = (y[idx].to(device=device, dtype=torch.float32) - model.target_mean) / model.target_scale
        parts = loss_parts((ddp(source) - target).square())
        opt.zero_grad(set_to_none=True)
        parts.mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        loss.add_(parts.detach())
    dist.all_reduce(loss)
    return updates, (loss / (world*updates)).tolist()


def run(rank, device):
    assert dist.get_world_size() == 2
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parent = HERE / "latest.pt"
    assert digest(parent) == PARENT_LATEST and digest(HERE / "best.pt") == PARENT_BEST
    original = torch.load(parent, map_location="cpu", weights_only=True)
    parent_best = torch.load(HERE / "best.pt", map_location="cpu", weights_only=True)
    cfg = json.loads((HERE / "configuration.json").read_text())
    assert original["signature"] == parent_best["signature"] == cfg["signature"]
    parent_epoch = len(original["history"])
    assert parent_epoch == parent_best["epoch"] == 40
    rows = json.loads((HERE / "manifest.json").read_text())["videos"]
    caches = open_caches(rows, False)
    train = [pair for ds in caches["train"].values() for pair in ds]
    OUTPUT.mkdir(exist_ok=True)
    latest = OUTPUT / "latest.pt"
    settings = dict(parent_latest=PARENT_LATEST, parent_best=PARENT_BEST, parent_epoch=40,
                    original_run=cfg["signature"], script_sha256=digest(Path(__file__).resolve()),
                    max_epoch=MAX_EPOCH, patience=PATIENCE, min_delta=MIN_DELTA)
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        assert saved["settings"] == settings
    else:
        saved = dict(model=original["model"], optimizer=original["optimizer"], history=[],
                     best=parent_best, reference_q=parent_best["q"], reference_epoch=parent_epoch,
                     settings=settings)

    model = MemoryTranslator().to(device)
    model.load_state_dict(saved["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    opt.load_state_dict(saved["optimizer"])
    ddp = DDP(model, device_ids=[rank], broadcast_buffers=False)
    history, best = saved["history"], saved["best"]
    reference_q, reference_epoch = saved["reference_q"], saved["reference_epoch"]
    for epoch in range(parent_epoch+len(history)+1, MAX_EPOCH+1):
        if epoch-1-reference_epoch >= PATIENCE:
            break
        begin = time.monotonic()
        updates, loss = train_epoch(epoch, train, ddp, opt, rank, device)
        scores = validate(model, caches["validation"], rank, device)
        q = q_score(scores)
        assert math.isfinite(q)
        if q > best["q"]:
            best = dict(q=q, epoch=epoch, model={k: t.detach().cpu() for k, t in model.state_dict().items()})
        if q >= reference_q + MIN_DELTA:
            reference_q, reference_epoch = q, epoch
        entry = dict(epoch=epoch, updates=updates, seconds=time.monotonic()-begin, q=q,
                     train_normalized_mse=loss, validation=scores, reference_epoch=reference_epoch)
        history.append(entry)
        if rank == 0:
            save_model(latest, dict(model=model.state_dict(), optimizer=opt.state_dict(), history=history,
                                    best=best, reference_q=reference_q, reference_epoch=reference_epoch,
                                    settings=settings))
            write_json(OUTPUT / "history.json", history)
            print(f"epoch={epoch} q={q:.6f} best={best['q']:.6f}@{best['epoch']} patience={epoch-reference_epoch}/{PATIENCE}", flush=True)
        dist.barrier()

    model.load_state_dict(best["model"])
    scores = validate(model, caches["validation"], rank, device, old=load_old(device))
    if rank == 0:
        assert abs(q_score(scores) - best["q"]) < 1e-10
        selected = OUTPUT / "best.pt"
        save_model(selected, best)
        stop = history[-1]["epoch"]
        write_json(OUTPUT / "validation.json", dict(
            from_epoch=parent_epoch, last_epoch=stop, epoch=best["epoch"], q=best["q"], prior_q=parent_best["q"],
            stopped_by="patience" if stop-reference_epoch >= PATIENCE else "epoch_ceiling",
            last_significant_improvement=reference_epoch, settings=settings,
            checkpoint_sha256=digest(selected), validation=scores))
        print("CONTINUATION_COMPLETE", flush=True)


if __name__ == "__main__":
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    try:
        run(local, torch.device("cuda", local))
    finally:
        dist.destroy_process_group()
