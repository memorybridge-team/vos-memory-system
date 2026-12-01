"""Fit the residual translator on two GPUs and select by split/field-balanced R²."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from build_manifest import CUTOFFS, HERE, digest, write_json
from translator import FIELDS, WIDTH, MemoryTranslator

SEED = 7
BATCH_PER_GPU = 512
EPOCHS = 40
CHUNK = 8192


def open_caches(rows, smoke):
    root = HERE / ("smoke_pairs" if smoke else "pairs")
    fingerprint = hashlib.sha256((digest(HERE / "manifest.json") + digest(HERE / "collect.py")).encode()).hexdigest()
    groups = {role: {dataset: [] for dataset in CUTOFFS} for role in ("train", "validation")}
    for row in rows:
        path = root / row["dataset"] / row["role"] / (row["video"] + ".pt")
        if smoke and not path.exists():
            continue
        saved = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
        x, y = saved["x"], saved["y"]
        assert saved["fingerprint"] == fingerprint
        assert x.dtype == y.dtype == torch.float16 and x.shape == y.shape == (len(saved["position"]), WIDTH)
        groups[row["role"]][row["dataset"]].append((x, y))
    assert len(list(root.glob("*/*/*.pt"))) == sum(len(v) for group in groups.values() for v in group.values())
    for role, group in groups.items():
        for ds, caches in group.items():
            assert len(caches) == (1 if smoke else CUTOFFS[ds][role])
    return groups


def stats_update(acc, x):
    acc[0].add_(x.sum(dim=0, dtype=torch.float64))
    acc[1].add_(x.square().sum(dim=0, dtype=torch.float64))
    acc[2].add_(len(x))


@torch.no_grad()
def normalize(model, caches, rank, device):
    world = dist.get_world_size()
    for col, side in enumerate(("source", "target")):
        acc = torch.zeros(3, WIDTH, dtype=torch.float64, device=device)
        for pair in caches[rank::world]:
            for block in pair[col].split(CHUNK):
                stats_update(acc, block.to(device=device, dtype=torch.float32))
        dist.all_reduce(acc)
        mean = acc[0] / acc[2]
        scale = (acc[1] / acc[2] - mean.square()).clamp_min(1e-4).sqrt()
        getattr(model, side + "_mean").copy_(mean)
        getattr(model, side + "_scale").copy_(scale)


def loss_parts(squared_error):
    return torch.stack([squared_error[..., field].mean() for field in FIELDS.values()])


@torch.no_grad()
def validate(model, groups, rank, device, old=None):
    world = dist.get_world_size()
    totals = {}
    model.eval()
    for ds, caches in groups.items():
        methods = ("translator", "direct", "davis_v1") if old is not None else ("translator", "direct")
        sse = {m: torch.zeros(WIDTH, device=device, dtype=torch.float64) for m in methods}
        cross = torch.zeros(len(methods), len(FIELDS), 3, device=device, dtype=torch.float64)
        acc = torch.zeros(3, WIDTH, dtype=torch.float64, device=device)
        for x, y in caches[rank::world]:
            for raw, target in zip(x.split(CHUNK), y.split(CHUNK)):
                raw = raw.to(device=device, dtype=torch.float32)
                target = target.to(device=device, dtype=torch.float32)
                stats_update(acc, target)
                preds = [model(raw) * model.target_scale + model.target_mean, raw]
                if old is not None:
                    preds.append(old(raw) * old.target_scale + old.target_mean)
                for i, (m, pred) in enumerate(zip(methods, preds)):
                    if m != "direct":
                        pred[:, 64].clamp_(0, 15)
                    sse[m].add_((pred - target).square().sum(dim=0, dtype=torch.float64))
                    if old is not None:
                        for j, f in enumerate(FIELDS.values()):
                            a, b = pred[:, f], target[:, f]
                            cross[i, j, 0] += (a*b).sum(dtype=torch.float64)
                            cross[i, j, 1] += a.square().sum(dtype=torch.float64)
                            cross[i, j, 2] += b.square().sum(dtype=torch.float64)
        dist.all_reduce(acc)
        if old is not None:
            dist.all_reduce(cross)
        count = acc[2]
        m2 = (acc[1] - acc[0].square()/count).clamp_min(0)
        valid = m2 / count > 1e-12
        totals[ds] = {}
        for i, m in enumerate(methods):
            dist.all_reduce(sse[m])
            results = {}
            for j, (name, f) in enumerate(FIELDS.items()):
                eligible = valid[f]
                error = sse[m][f]
                r2 = 1 - error[eligible].sum() / m2[f][eligible].sum()
                result = dict(r2=float(r2), mse=float(error.mean()/count[0]),
                              normalized_mse=float((error/model.target_scale[f].double().square()).mean()/count[0]))
                if old is not None:
                    dot, a2, b2 = cross[i,j]
                    result["cosine"] = float(dot / (a2*b2).sqrt())
                results[name] = result
            totals[ds][m] = results
    return totals


def q_score(metrics):
    return sum(r["r2"] for group in metrics.values() for r in group["translator"].values()) / (len(metrics)*len(FIELDS))


def load_old(device):
    path = HERE.parent / "translator-fifo-v1"
    spec = importlib.util.spec_from_file_location("davis_fifo_v1", path / "translator.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.MemoryTranslator().to(device).eval()
    model.load_state_dict(torch.load(path / "best.pt", map_location=device, weights_only=True)["model"])
    return model


def save_model(path, state):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def fit(args):
    rank = int(os.environ["LOCAL_RANK"])
    assert dist.get_world_size() == 2
    device = torch.device("cuda", rank)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = HERE / "manifest.json"
    paths = [manifest, HERE / "collect.py", HERE / "fit.py", HERE / "translator.py"]
    signature = hashlib.sha256("".join(digest(p) for p in paths).encode()).hexdigest()
    rows = json.loads(manifest.read_text())["videos"]
    caches = open_caches(rows, args.smoke)
    train = [pair for ds in caches["train"].values() for pair in ds]
    model = MemoryTranslator().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    output = HERE / "smoke_fit" if args.smoke else HERE
    output.mkdir(exist_ok=True)
    latest = output / "latest.pt"
    best = output / "best.pt"
    if latest.exists():
        saved = torch.load(latest, map_location=device, weights_only=True)
        assert saved["signature"] == signature
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        history, best_q = saved["history"], saved["best_q"]
    else:
        normalize(model, train, rank, device)
        history, best_q = [], float("-inf")
    distributed = DDP(model, device_ids=[rank], broadcast_buffers=False)
    if rank == 0:
        write_json(output / "configuration.json", dict(
            signature=signature, manifest_sha256=digest(manifest), epochs=3 if args.smoke else EPOCHS,
            seed=SEED, learning_rate=.001, optimizer="AdamW", weight_decay=.01, gradient_clip=5,
            batch_per_gpu=BATCH_PER_GPU, world_size=2, partitions={
                role: {ds: {"videos": len(items), "pairs": sum(len(x) for x, _ in items)}
                       for ds, items in selections.items()} for role, selections in caches.items()
            }))
    for epoch in range(len(history)+1, (3 if args.smoke else EPOCHS)+1):
        begin = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        generator = torch.Generator().manual_seed(SEED + epoch)
        order = torch.randperm(len(train), generator=generator).tolist()
        active_batches = math.ceil(len(order)/dist.get_world_size())
        if len(order) % dist.get_world_size():
            order.append(order[0])
        sampler = torch.Generator().manual_seed(SEED + 1000*epoch + rank)
        train_loss = torch.zeros(len(FIELDS), device=device)
        distributed.train()
        for i in order[rank::dist.get_world_size()]:
            x,y = train[i]
            indices = torch.randint(len(x), (BATCH_PER_GPU,), generator=sampler)
            x = x[indices].to(device=device, dtype=torch.float32)
            target = (y[indices].to(device=device, dtype=torch.float32) - model.target_mean) / model.target_scale
            parts = loss_parts((distributed(x) - target).square())
            opt.zero_grad(set_to_none=True)
            parts.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            train_loss.add_(parts.detach())
        dist.all_reduce(train_loss, op=dist.ReduceOp.SUM)
        metrics = validate(model, caches["validation"], rank, device)
        q = q_score(metrics)
        assert math.isfinite(q)
        peak = torch.tensor(torch.cuda.max_memory_allocated(), device=device)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        entry = dict(epoch=epoch, updates=active_batches, seconds=time.monotonic()-begin,
                     train_normalized_mse=(train_loss/(dist.get_world_size()*active_batches)).tolist(),
                     q=q, validation=metrics, max_peak_bytes=int(peak))
        if q > best_q:
            best_q = q
            if rank == 0:
                save_model(best, dict(model=model.state_dict(), epoch=epoch, q=q, signature=signature))
        history.append(entry)
        if rank == 0:
            save_model(latest, dict(model=model.state_dict(), optimizer=opt.state_dict(),
                                    history=history, signature=signature, best_q=best_q))
            write_json(output / "history.json", history)
            print(json.dumps(entry, allow_nan=False), flush=True)
        dist.barrier()
    chosen = torch.load(best, map_location=device, weights_only=True)
    assert chosen["signature"] == signature and chosen["q"] == best_q
    model.load_state_dict(chosen["model"])
    metrics = validate(model, caches["validation"], rank, device, old=load_old(device))
    if rank == 0:
        write_json(output / "validation.json", dict(epoch=chosen["epoch"], q=chosen["q"],
                                                  checkpoint_sha256=digest(best), validation=metrics))
        print("TRAINING_COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    try:
        fit(args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
