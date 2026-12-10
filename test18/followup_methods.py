"""Prompt reconstruction and prompt-attention interventions for test18."""
from collections import defaultdict
from contextlib import contextmanager
import importlib.util
import math
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
from sam2.modeling.sam.transformer import apply_rotary_enc

import experiment as base

FEATURE_ROOT = Path('/workspace/linear-transfer-large-20261108')
FEATURE_CODE = FEATURE_ROOT / 'experiments_v4/feat_path_check.py'
FEATURE_WEIGHTS = FEATURE_ROOT / 'runs/feat-path-20261109/feature_maps.pt'
ARMS = {'feature': ('TT', 'feature_trunk3'),
        'bias': ('TT', 'prompt_half', 'prompt_quarter')}
FACTORS = {'prompt_half': .5, 'prompt_quarter': .25, 'identity_bias': 1.0}


def feature_library():
    spec = importlib.util.spec_from_file_location('test18_feature_reference', FEATURE_CODE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def capture_prompt_trunk(small):
    """Capture the first actual Small backbone call at prompt time, once per case."""
    cache = {}
    def capture(module, args, output):
        if cache:
            return
        s16, s32 = output[2], output[3]
        assert s16.shape == (1, 384, 64, 64)
        assert s32.shape == (1, 768, 32, 32)
        cache['s16'] = s16.detach().cpu().clone()
        cache['s32'] = s32.detach().cpu().clone()
    handle = small.image_encoder.trunk.register_forward_hook(capture)
    try:
        yield cache
    finally:
        handle.remove()


class FeaturePrompt:
    def __init__(self, target):
        self.library = feature_library()
        raw = torch.load(FEATURE_WEIGHTS, map_location='cpu', weights_only=True)['trunk3']
        self.weight = raw['weight'].double().to(target.device)
        self.bias = raw['bias'].double().to(target.device)
        assert self.weight.shape == (4224, 256) and self.bias.shape == (256,)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            blank = torch.zeros(1, 3, 1024, 1024, device=target.device)
            self.template = dict(target.forward_image(blank))
        self.template['backbone_fpn'] = [torch.zeros_like(f) for f in self.template['backbone_fpn']]
        self.template['vision_features'] = self.template['backbone_fpn'][-1]

    def reconstruct(self, cache, target, video, obj, start):
        s16 = cache['s16'].to(target.device).float()
        s32 = cache['s32'].to(target.device).float()
        trunk = torch.cat((s16, F.interpolate(s32, scale_factor=2, mode='nearest')), dim=1)[0]
        # trunk3 uses only ft; fs is intentionally unused by the established mapper.
        top = self.library.apply_map('trunk3', None, trunk, self.weight, self.bias)
        blank = torch.zeros(3, 1024, 1024, device=target.device)
        mask = video.labels(start)[0] == obj
        record = self.library.cond_memory(target, blank, self.template, top,
                                          mask, start, len(video.frames))
        assert record.shape == (64, 64, 64) and torch.isfinite(record).all()
        return record


def replace_prompt(state, record):
    cond = state.is_conditioning[0, 0] & state.validity[0, 0]
    assert int(cond.sum()) == 1
    spatial = state.spatial_memory.clone()
    spatial[0, 0, cond] = record.to(spatial.device, spatial.dtype)
    result = state.with_continuous(spatial_memory=spatial,
        object_pointer=state.object_pointer.clone(), presence_logits=state.presence_logits.clone(),
        positional_information=state.positional_information)
    assert torch.equal(result.spatial_memory[0, 0, ~cond], state.spatial_memory[0, 0, ~cond])
    assert torch.equal(result.object_pointer, state.object_pointer)
    return result


def biased_forward(module, q, k, v, num_k_exclude_rope, factor, prompt_length):
    """SAM RoPEAttention forward with an additive prompt-only log(factor) mask."""
    q, k, v = module.q_proj(q), module.k_proj(k), module.v_proj(v)
    q = module._separate_heads(q, module.num_heads)
    k = module._separate_heads(k, module.num_heads)
    v = module._separate_heads(v, module.num_heads)
    width = height = math.sqrt(q.shape[-2])
    module.freqs_cis = module.freqs_cis.to(q.device)
    if module.freqs_cis.shape[0] != q.shape[-2]:
        module.freqs_cis = module.compute_cis(end_x=width, end_y=height).to(q.device)
    if q.shape[-2] != k.shape[-2]:
        assert module.rope_k_repeat
    num_k_rope = k.size(-2) - num_k_exclude_rope
    assert prompt_length <= num_k_rope
    q, k[:, :, :num_k_rope] = apply_rotary_enc(q, k[:, :, :num_k_rope],
        freqs_cis=module.freqs_cis, repeat_freqs_k=module.rope_k_repeat)
    mask = None
    if factor != 1.0:
        mask = torch.zeros(1, 1, 1, k.shape[-2], device=q.device, dtype=q.dtype)
        mask[..., :prompt_length] = math.log(factor)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
        dropout_p=module.dropout_p if module.training else 0.0)
    return module.out_proj(module._recombine_heads(out))


@contextmanager
def prompt_bias(target, state, factor, steps):
    assert 0 < factor <= 1
    expected = base.prompt_tokens(state).to(target.device)
    assert expected.shape[1] == 4096
    counts = defaultdict(int)
    modules = [layer.cross_attn_image for layer in target.memory_attention.layers]
    assert all('forward' not in module.__dict__ for module in modules)
    def forward(module, q, k, v, num_k_exclude_rope=0):
        assert torch.equal(v[:, :4096], expected), 'unexpected prompt token order'
        counts[module] += 1
        return biased_forward(module, q, k, v, num_k_exclude_rope, factor, 4096)
    try:
        for module in modules:
            module.forward = MethodType(forward, module)
        yield
        assert len(counts) == len(modules) and set(counts.values()) == {steps}
    finally:
        for module in modules:
            del module.forward
