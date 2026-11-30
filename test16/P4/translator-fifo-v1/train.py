import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from run import InferenceCore, load_model, mask, rgb
from translator import MemoryTranslator

ROOT = Path("/workspace/cutie-p3-20261129")
OUT = ROOT / "translator-fifo-v1"
SOURCE = ROOT / "expanded/full2017-external20"
DATA = SOURCE / "assets/davis2017"
SEED = 20261130
GPU0 = "GPU-0c560aa0-beab-2263-ebfa-6afec4e80208"
EPOCHS = 40


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def setup():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU0 or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected only physical GPU0")
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def split():
    manifest = SOURCE / "manifests"
    names = (manifest / "d17-train.txt").read_text().split()
    external = (manifest / "d17-val.txt").read_text().split()
    ordered = sorted(names, key=lambda v: hashlib.sha256(f"{SEED}:{v}".encode()).digest())
    assert len(set(ordered)) == 60 and len(set(external)) == 30 and not set(names) & set(external)
    data = dict(train=ordered[12:], dev=ordered[:12], official_val=external)
    write_json(OUT / "split.json", data)
    return data


def inputs(v):
    frames = sorted((DATA / "JPEGImages/480p" / v).glob("*.jpg"), key=lambda p:int(p.stem))
    ann = DATA / "Annotations/480p" / v
    labels = torch.as_tensor(mask(ann / (frames[0].stem + ".png"), False).astype("int64"), device="cuda")
    labels[labels == 255] = 0
    ids = [i for i in labels.unique().tolist() if i]
    return frames, labels, ids, ann


def nets():
    args = SimpleNamespace(config=ROOT / "upstream/cutie/config", weights=ROOT / "weights")
    return [load_model(size, args) for size in ("small", "base")]


@torch.inference_mode()
def extract(v, models, dest):
    cores = [InferenceCore(net, cfg) for net, cfg in models]
    frames, prompt, ids, _ = inputs(v)
    sampled = [[], []]
    generator = torch.Generator().manual_seed(int(hashlib.sha256(v.encode()).hexdigest()[:12], 16))
    for i, path in enumerate(frames):
        frame = rgb(path)
        for core in cores:
            core.step(frame, prompt if i == 0 else None, ids if i == 0 else None)
        if cores[0].last_mem_ti != cores[1].last_mem_ti:
            raise ValueError("Write clocks differ")
        if cores[0].last_mem_ti != i:
            continue
        banks = [core.memory.work_mem for core in cores]
        grid = cores[0].memory.HW
        assert cores[1].memory.HW == grid and banks[0].buckets == banks[1].buckets
        for bucket, objects in banks[0].buckets.items():
            assert banks[0].k[bucket].shape == banks[1].k[bucket].shape
            # Use only the newest write. Sampling all retained slots would duplicate earlier writes.
            for obj in objects:
                idx = torch.randperm(grid, generator=generator)[:256].cuda()
                for j, bank in enumerate(banks):
                    rows = torch.cat((bank.k[bucket][..., -grid:], bank.s[bucket][..., -grid:].log(),
                                      bank.v[obj][..., -grid:]), dim=1)[0, :, idx].T
                    sampled[j].append(rows.half().cpu())
    x, y = (torch.cat(parts) for parts in sampled)
    assert x.shape == y.shape and torch.isfinite(x).all() and torch.isfinite(y).all()
    save(dest, {"x": x, "y": y})


def load_data(names):
    data = []
    for v in names:
        item = torch.load(OUT / "pairs" / f"{v}.pt", map_location="cpu", weights_only=True)
        data.append((item["x"], item["y"]))
    return data


def moments(data, index):
    total = count = square = 0
    for pair in data:
        x = pair[index].float()
        total += x.sum(0)
        square += x.square().sum(0)
        count += len(x)
    mean = total / count
    return mean, (square / count - mean.square()).clamp_min(1e-4).sqrt()


def loss_parts(pred, target):
    error = (pred - target).square()
    return torch.stack([error[:, :64].mean(), error[:, 64].mean(), error[:, 65:].mean()])


@torch.no_grad()
def validate(model, data):
    losses, identity = [], []
    for x, y in data:
        chunks, raw = [], []
        for a, b in zip(x.split(2048), y.split(2048)):
            a, b = a.cuda().float(), b.cuda().float()
            target = (b - model.target_mean) / model.target_scale
            chunks.append(loss_parts(model(a), target) * len(a))
            raw.append(loss_parts((a - model.target_mean) / model.target_scale, target) * len(a))
        losses.append(sum(chunks) / len(x))
        identity.append(sum(raw) / len(x))
    return torch.stack(losses).mean(0).tolist(), torch.stack(identity).mean(0).tolist()


def main():
    setup()
    ds = split()
    cache = OUT / "pairs"
    cache.mkdir(exist_ok=True)
    missing = [v for v in ds["train"] + ds["dev"] if not (cache / f"{v}.pt").exists()]
    if missing:
        frozen = nets()
        for v in missing:
            extract(v, frozen, cache / f"{v}.pt")
            print("paired", v, flush=True)
        del frozen
    train, dev = load_data(ds["train"]), load_data(ds["dev"])
    model = MemoryTranslator().cuda()
    for i, name in enumerate(("source", "target")):
        mean, scale = moments(train, i)
        getattr(model, name + "_mean").copy_(mean)
        getattr(model, name + "_scale").copy_(scale)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    latest = OUT / "latest.pt"
    epoch0, history, best = 0, [], float("inf")
    if latest.exists():
        c = torch.load(latest, map_location="cuda", weights_only=True)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["optimizer"])
        epoch0, history, best = c["epoch"], c["history"], c["best"]
    for epoch in range(epoch0 + 1, EPOCHS + 1):
        g = torch.Generator().manual_seed(SEED + epoch)
        losses = []
        # Each video gets equal update count; token rows are sampled with replacement.
        schedule = torch.randperm(len(train) * 8, generator=g).tolist()
        for i in schedule:
            x, y = train[i % len(train)]
            idx = torch.randint(len(x), (512,), generator=g)
            a, b = x[idx].cuda().float(), y[idx].cuda().float()
            parts = loss_parts(model(a), (b - model.target_mean) / model.target_scale)
            loss = parts.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        val, raw = validate(model, dev)
        record = dict(epoch=epoch, steps=epoch * len(schedule), train=torch.stack(losses).mean().item(),
                      dev_key_logshrink_value=val, direct_dev=raw)
        history.append(record)
        metric = sum(val) / len(val)
        if metric < best:
            best = metric
            save(OUT / "best.pt", dict(model=model.state_dict(), epoch=epoch, dev_loss=metric))
        save(latest, dict(model=model.state_dict(), optimizer=opt.state_dict(), epoch=epoch, history=history, best=best))
        write_json(OUT / "history.json", history)
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
