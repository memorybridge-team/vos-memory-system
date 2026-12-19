"""gpu-server: dump one case's memory at every stage of the Small -> Large handoff.

Run inside ~/cmmt-six-direction-training (`. ./env.sh`). Reads only existing
states and trained artifacts; nothing is trained or selected here.

Stages per valid record (spatial [C,H,W], pointer [D]):
  S       Small memory (source)
  L       Large memory (target, own rollout)
  conv    closed-form linear map (conv3x3 + spatial mean, shared) from
          linear-transfer-large-20261108
  stitch  Transformer translator after its stitching (linear) layer
  tf      Transformer translator final output (stitch + Pre-LN block)
Also saves the RGB frames and GT masks of the record frames (downsized).

Usage: python3 server_dump.py <case_relative> <out.npz> [direction]
  case_relative e.g. PUMaVOS/validation/pumavos_dog_tail_obj1_switch636
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from vos_memory_inspector.translator_artifact import load_learned_translator

STATES = Path("/workspace/states")
RUN = Path.home() / "cmmt-six-direction-training"
LINEAR = Path("/workspace/linear-transfer-large-20261108/vos/mappers_fp32.pt")
DATA = {
    "PUMaVOS": Path("/workspace/j700qtcgrg/CMMT/data/PUMaVOS/extracted/PUBLIC_PUMaVOS"),
}
KEY = {"small": "S", "base_plus": "B", "large": "L"}


def load_state(model, rel):
    return torch.load(STATES / model / f"{rel}.pt", map_location="cpu", weights_only=False)["canonical_state"]


def conv_map(x, maps):
    """Contract: conv2d(x, W[:576]->[Cout,Cin,3,3], b, pad=1) + mean_hw(x) @ W[576:640]."""
    W, b = maps["weight"].float(), maps["bias"].float()
    cin = x.shape[1]
    k = W[: 9 * cin].reshape(3, 3, cin, -1).permute(3, 2, 0, 1)
    out = F.conv2d(x, k, b, padding=1)
    return out + (x.mean((2, 3)) @ W[9 * cin :])[:, :, None, None]


def ptr_map(p, x, maps):
    return torch.cat([p, x.mean((2, 3))], 1) @ maps["weight"].float() + maps["bias"].float()


def main():
    rel, out = sys.argv[1], sys.argv[2]
    src, dst = (sys.argv[3] if len(sys.argv) > 3 else "small-to-large").split("-to-")
    s, t = load_state(src, rel), load_state(dst, rel)
    valid = s.validity[0, 0] & t.validity[0, 0]
    assert torch.equal(s.frame_indices[0, 0][valid], t.frame_indices[0, 0][valid])
    idx = torch.nonzero(valid).flatten()
    xs = s.spatial_memory[0, 0, idx].float()  # [N,C,H,W]
    ps = s.object_pointer[0, 0, idx].float()
    xt = t.spatial_memory[0, 0, idx].float()
    pt = t.object_pointer[0, 0, idx].float()

    saved = {
        "case": rel, "direction": f"{src}-to-{dst}",
        "frames_idx": s.frame_indices[0, 0, idx].numpy(),
        "is_cond": s.is_conditioning[0, 0, idx].numpy(),
        "switch": int(s.switch_frame),
        "S_mem": xs.half().numpy(), "S_ptr": ps.numpy(),
        "L_mem": xt.half().numpy(), "L_ptr": pt.numpy(),
    }

    with torch.no_grad():
        pair = f"{KEY[src]}2{KEY[dst]}"
        lin = torch.load(LINEAR, map_location="cpu", weights_only=False)["maps"].get(pair)
        if lin is not None:
            saved["conv_mem"] = conv_map(xs, lin["spatial"]["conv3_mean"]["shared"]).half().numpy()
            saved["conv_ptr"] = ptr_map(ps, xs, lin["pointer"]["pointer_mean"]["shared"]).numpy()

        tr = load_learned_translator(RUN / f"{src}-to-{dst}" / "train" / "paired_translators.pt", "transformer")
        sp = tr.spatial
        tokens = sp.stitch(xs.flatten(2).transpose(1, 2))
        n, c, h, w = xs.shape
        saved["stitch_mem"] = tokens.transpose(1, 2).reshape(n, -1, h, w).half().numpy()
        # attention of the translator's own block (query = every position, keys = reduced grid)
        attn = sp.blocks[0].attn
        if attn is not None:
            normed = sp.blocks[0].norm_attn(tokens)
            q = attn.q(normed + attn.pos_query)
            grid = normed.transpose(1, 2).reshape(n, -1, h, w)
            red = attn.sr_norm(attn.sr(grid).flatten(2).transpose(1, 2)) if attn.sr is not None else normed
            k = attn.k(red + attn.pos_key)
            hd = c // attn.num_heads
            qh = q.view(n, -1, attn.num_heads, hd).transpose(1, 2)
            kh = k.view(n, -1, attn.num_heads, hd).transpose(1, 2)
            a = torch.softmax(qh @ kh.transpose(-1, -2) / hd**0.5, -1).mean(1)  # [N, HW, HW']
            saved["tf_attn"] = a.half().numpy()
            saved["tf_attn_grid"] = np.array(attn.reduced_grid)
        sp_out, p_out = tr.translate_tensors(xs[None, None], ps[None, None])
        saved["tf_mem"] = sp_out[0, 0].half().numpy()
        saved["tf_ptr"] = p_out[0, 0].numpy()

    ds = rel.split("/")[0]
    video = rel.split("/")[-1].split("_", 1)[1].rsplit("_obj", 1)[0]
    obj = int(rel.split("_obj")[1].split("_")[0])
    root = DATA[ds]
    imgs, masks = [], []
    for f in saved["frames_idx"]:
        im = Image.open(root / "JPEGImages" / video / f"frame_{f:06d}.jpg").convert("RGB")
        im.thumbnail((384, 384))
        imgs.append(np.array(im))
        mp = root / "Annotations" / video / f"frame_{f:06d}.png"
        if mp.exists():
            m = np.array(Image.open(mp))
            m = (m == obj) if m.ndim == 2 else (m[..., 0] > 0)
            masks.append(np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(im.size[:2], Image.NEAREST)) > 0)
        else:
            masks.append(np.zeros(im.size[::-1], bool))
    saved["img"] = np.stack(imgs)
    saved["gt"] = np.stack(masks)
    np.savez_compressed(out, **saved)
    print("saved", out, {k: getattr(v, "shape", v) for k, v in saved.items() if k not in ("case",)})


if __name__ == "__main__":
    main()
