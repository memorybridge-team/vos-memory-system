"""Apply a fitted Small -> Base+ memory map with the no-object terms stripped.

SAM2.1 marks a frame whose object score is not positive by (a) adding the constant vector
no_obj_embed_spatial to every position of the spatial memory and (b) replacing the object pointer by
the constant no_obj_ptr. Both constants belong to the model, not to the scene. Before a map is fitted
they are taken out of each model's records; at inference only Small's flag is known, so a flagged
record gets Base+'s constants back:

    flagged record (pointer == Small's no_obj_ptr):  spatial = T(x - e_S) + e_B,   pointer = no_obj_ptr_B
    other record:                                    spatial = T(x),               pointer = P(p, mean x)

e_S / e_B are only removed and added where sb_strip_closed_form.py measured that the embedding is
really present (cfg S_cond, S_rest, B_cond, B_rest). One module serves the state-level evaluation
(sb_strip_closed_form.py) and the live evaluator (experiments_v5), so both run the same arithmetic.
"""
import torch
import torch.nn.functional as F


def no_object(pointer, no_obj_ptr):
    """[k] bool: the pointer is the model's learned no-object pointer (rule of large_closed_form.Sums)."""
    ref = no_obj_ptr.to(device=pointer.device, dtype=torch.float64)
    return (pointer.double() - ref).norm(dim=1) < 1e-3 * ref.norm()


def conv_map(spatial, x):
    """Exported spatial map: conv2d(x, W[:576] as 3x3) + bias + mean_hw(x) @ W[576:640] (affine maps have zeros off the centre)."""
    w = spatial["weight"].to(x)
    kernel = w[:576].reshape(3, 3, 64, 64).permute(3, 2, 0, 1).contiguous()
    return F.conv2d(x, kernel, spatial["bias"].to(x), padding=1) + (x.mean((2, 3)) @ w[576:640])[:, :, None, None]


def pointer_map(pointer_map_, p, x):
    return torch.cat((p, x.mean((2, 3))), 1) @ pointer_map_["weight"].to(p) + pointer_map_["bias"].to(p)


def gate(cond, on_cond, on_rest):
    """[k] bool: record is conditioning and on_cond, or recent and on_rest."""
    zero = torch.zeros_like(cond)
    return (cond if on_cond else zero) | (~cond if on_rest else zero)


def translate(x, p, cond, spatial, pointer, cfg, gain=None):
    """x [k,64,H,W] float32, p [k,256] float32, cond [k] bool. Returns dict(content, raw, ptr, flag).

    content is the map output on stripped input (the target's constant-free content); raw adds Base+'s
    embedding back on flagged records and is what the target model receives. gain (scalar or [1,64,1,1])
    rescales content around each record's channel mean before the embedding is added back.
    """
    flag = no_object(p, cfg["nop_S"])
    drop = flag & gate(cond, cfg["S_cond"], cfg["S_rest"])
    xs = x - drop[:, None, None, None].to(x) * cfg["e_S"].to(x)[None, :, None, None]
    content = conv_map(spatial, xs)
    if gain is not None:
        centre = content.mean((2, 3), keepdim=True)
        content = centre + gain * (content - centre)
    back = flag & gate(cond, cfg["B_cond"], cfg["B_rest"])
    raw = content + back[:, None, None, None].to(x) * cfg["e_B"].to(x)[None, :, None, None]
    ptr = torch.where(flag[:, None], cfg["nop_B"].to(p)[None], pointer_map(pointer, p, xs))
    return dict(content=content, raw=raw, ptr=ptr, flag=flag)
