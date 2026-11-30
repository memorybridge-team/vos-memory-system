"""Same-model Cutie controls for the two DAVIS 480p pilot sequences."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict
from cutie.inference.inference_core import InferenceCore
from cutie.inference.utils.args_utils import get_dataset_cfg
from cutie.model.cutie import CUTIE
from handoff import REVISION, extract_state, inject_state, state_tree


def load_model(size, args):
    with initialize_config_dir(version_base="1.3", config_dir=str(args.config.resolve())):
        cfg = compose(config_name="eval_config", overrides=[f"model={size}", "dataset=d17-val"])
    get_dataset_cfg(cfg)
    with open_dict(cfg.model):
        cfg.model.resnet_model_path = str(args.weights.resolve())
    if cfg.mem_every != 5 or cfg.use_long_term or cfg.amp or cfg.flip_aug:
        raise ValueError("Unexpected DAVIS FIFO pilot policy")
    net = CUTIE(cfg)
    weights = torch.load(args.weights / f"cutie-{size}-mega.pth", map_location="cpu", weights_only=True)
    net.load_state_dict(weights, strict=True)
    return net.eval().cuda(), cfg


def read_frame(path):
    with Image.open(path) as image:
        data = np.asarray(image.convert("RGB")).copy()
    if min(data.shape[:2]) != 480:
        raise ValueError(f"Expected official DAVIS 480p frame at {path}")
    return torch.from_numpy(data).permute(2, 0, 1).cuda().float().div_(255)


def traced_step(core, rgb, mask=None, ids=None, end=False):
    captured = {}
    def after_read(module, args, output):
        captured["readout"] = output[0].detach()
    def after_decode(module, args, output):
        captured["decoder_logits"] = output[1].detach()
    read = core.network.object_transformer.register_forward_hook(after_read)
    decode = core.network.mask_decoder.register_forward_hook(after_decode)
    try:
        prob = core.step(rgb, mask, ids, idx_mask=True, end=end)
    finally:
        read.remove()
        decode.remove()
    captured["prob"] = prob
    captured["mask"] = core.output_prob_to_mask(prob)
    return captured


def compare(expected, actual, differences, field="root"):
    if isinstance(expected, torch.Tensor):
        if (not isinstance(actual, torch.Tensor) or expected.shape != actual.shape
                or expected.dtype != actual.dtype or expected.device != actual.device):
            raise ValueError(f"Incompatible tensors at {field}")
        if torch.equal(expected, actual):
            return
        delta = (expected.float() - actual.float()).abs().max().item()
        if not np.isfinite(delta):
            raise ValueError(f"Non-finite difference at {field}")
        differences[field] = delta
    elif isinstance(expected, dict):
        if list(expected) != list(actual):
            raise ValueError(f"Key membership/order differs at {field}")
        for key in expected:
            compare(expected[key], actual[key], differences, f"{field}.{key}")
    elif expected != actual:
        raise ValueError(f"Metadata differs at {field}: {expected} / {actual}")


def inventory(value):
    """Describe observed tensors and retain plain registry/clock metadata in the run log."""
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device)}
    if isinstance(value, dict):
        return {name: inventory(item) for name, item in value.items()}
    return value


def pilot(net, cfg, other_net, paths, annotation, switch, restored, output):
    ref = InferenceCore(net, cfg)
    other = InferenceCore(other_net, cfg)
    with Image.open(annotation) as image:
        mask = torch.from_numpy(np.asarray(image).copy()).long().cuda()
    ids = sorted(int(x) for x in mask.unique().tolist() if x not in (0, 255))
    if (mask == 255).any():
        raise ValueError("Pilot requires an unambiguous first-frame prompt")
    result = {"ids": ids, "switch": switch, "restored": restored, "frames": []}
    wait_for_long_bank = switch is None
    for t, path in enumerate(paths):
        rgb = read_frame(path)
        first_mask, first_ids = (mask, ids) if t == 0 else (None, None)
        reference = traced_step(ref, rgb, first_mask, first_ids, end=t == len(paths)-1)
        if wait_for_long_bank and switch is None and ref.memory.long_mem.engaged():
            switch = t
            result["switch"] = t
        if restored and t == switch:
            torch.cuda.synchronize()
            start = time.perf_counter()
            snapshot = extract_state(ref, mask_ids=ids, cursor=t)
            torch.cuda.synchronize()
            exported = time.perf_counter()
            other = inject_state(snapshot, other_net, cfg)
            torch.cuda.synchronize()
            result.update(snapshot_bytes=len(snapshot.data), export_ms=1000*(exported-start),
                          inject_ms=1000*(time.perf_counter()-exported))
            result["source_inventory"] = inventory(state_tree(ref, ids, t))
            delta = {}
            compare(state_tree(ref, ids, t), state_tree(other, ids, t), delta)
            result["at_import"] = delta
        elif not restored or (switch is not None and t > switch):
            candidate = traced_step(other, rgb, first_mask, first_ids, end=t == len(paths)-1)
            if switch is not None and t > switch:
                delta = {}
                compare(reference, candidate, delta, "output")
                compare(state_tree(ref, ids, t), state_tree(other, ids, t), delta, "state")
                result["frames"].append({"frame": t, "max_abs_if_unequal": delta})
    if switch is None or not result["frames"]:
        raise ValueError("Requested boundary was never exercised")
    output.write_text(json.dumps(result, indent=2) + "\n")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    for name in ("config", "weights", "davis", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--full-sequences", action="store_true")
    parser.add_argument("--check-long-bank", action="store_true",
                        help="Same-model restore when the first long-term bucket appears")
    args = parser.parse_args()
    if args.check_long_bank and not args.full_sequences:
        parser.error("--check-long-bank requires --full-sequences")
    args.out.mkdir(parents=True, exist_ok=False)
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise ValueError("Set CUBLAS_WORKSPACE_CONFIG before starting the pilot")
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    (args.out / "runtime.json").write_text(json.dumps({
        "cutie": REVISION, "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "seed": 0, "precision": "float32",
        "long_bank_check": args.check_long_bank,
        "protocol": "full sequences" if args.full_sequences else "first 16 frames; end at clip boundary",
    }, indent=2))
    for size in ("small", "base"):
        checkpoint = args.weights / f"cutie-{size}-mega.pth"
        with checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        (args.out / f"{size}-checkpoint.sha256").write_text(f"{digest}  {checkpoint.name}\n")
        net, cfg = load_model(size, args)
        other, _ = load_model(size, args)
        if args.check_long_bank:
            cfg.use_long_term = True
        videos = ("bmx-trees",) if args.check_long_bank else ("blackswan", "bmx-trees")
        for video in videos:
            root = args.davis
            paths = sorted((root / "JPEGImages/480p" / video).glob("[0-9]*.jpg"))
            count = {"blackswan": 50, "bmx-trees": 80}[video] if args.full_sequences else 16
            paths = paths if args.full_sequences else paths[:count]
            if [p.stem for p in paths] != [f"{i:05}" for i in range(count)]:
                raise ValueError(f"Incomplete pilot input: {video}")
            annotation = root / "Annotations/480p" / video / "00000.png"
            for switch in ((None,) if args.check_long_bank else (4, 5)):
                for restored in (False, True):
                    mode = "restore" if restored else "repeat"
                    output = args.out / f"{size}-{video}-{'firstLT' if switch is None else f't{switch}'}-{mode}.json"
                    pilot(net, cfg, other, paths, annotation, switch, restored, output)
                    print(output.name, flush=True)
        del net, other


if __name__ == "__main__":
    main()
