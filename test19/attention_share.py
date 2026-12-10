"""test19 diagnostic: how much of Large's memory attention goes to the first-prompt record.

For every frame after the switch, the cross-attention probabilities of the 4 memory-attention layers
are summed over key groups:
  cond       the conditioning (first-prompt) spatial record, 4096 tokens
  recent6..1 the six recent spatial records, by distance to the current frame (recent1 = previous frame)
  cond_ptr   the conditioning record's object pointer (4 tokens)
  other_ptr  the recent object pointers
and averaged over all 4096 query positions ('all') and over the query positions inside the ground-truth
object ('object', 64x64 nearest-area mask; NaN when the object is absent).

Arms: target (Large from the prompt), TT (parent translator), method1 (TT with Large's own first-prompt
record), a2 (test19 A2 translator). Scores are re-checked against the stored J&F so the hook is shown to
leave tracking unchanged.

  python3 attention_share.py smoke
  python3 attention_share.py run --worker N --workers K
"""
import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import random
import time
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F

from jf_eval import Sources, assemble
from unseen_eval import CHECKPOINTS, Video, continuations, rollout, summarize
from sam2.build_sam import build_sam2_video_predictor
from sam2.modeling.position_encoding import apply_rotary_enc
from vos_memory_inspector.vos_metrics import load_official_metrics

HERE = Path(__file__).resolve().parent
OUT = HERE / 'runs/attention-share'
SIX = Path.home() / 'cmmt-six-direction-training/six-direction-jf-full.vzL8SW/runs/unseen'
T19 = HERE / 'runs/unseen'
PROMPT = Path.home() / 'vos-memory-system/test18/runs/prompt-compare'
DATASETS = {'paper-puma': 'pumavos', 'full-m3': 'm3vos'}
SEGMENTS = ('cond', 'recent6', 'recent5', 'recent4', 'recent3', 'recent2', 'recent1', 'cond_ptr', 'other_ptr')
TOKENS = 4096
M3_PER_GROUP = 40  # TT failures and non-failures each, sampled with seed 7
SMOKE = ('full-m3', '0005_open_cup_7', 1)
SMOKE_FRAMES = 12


def replace_prompt(state, record):
    cond = state.is_conditioning[0, 0] & state.validity[0, 0]
    assert int(cond.sum()) == 1
    spatial = state.spatial_memory.clone()
    spatial[0, 0, cond] = record.to(spatial.device, spatial.dtype)
    return state.with_continuous(spatial_memory=spatial, object_pointer=state.object_pointer.clone(),
                                 presence_logits=state.presence_logits.clone(),
                                 positional_information=state.positional_information)


class Meter:
    """Records attention shares per frame while leaving the attention output untouched."""

    def __init__(self, model):
        self.model = model
        self.modules = [layer.cross_attn_image for layer in model.memory_attention.layers]
        assert all('forward' not in m.__dict__ for m in self.modules)

    def shares(self, module, q, k, num_k_exclude_rope, region):
        with torch.autocast('cuda', enabled=False):
            q, k = module.q_proj(q.float()), module.k_proj(k.float())
            q, k = module._separate_heads(q, module.num_heads), module._separate_heads(k, module.num_heads)
            side = math.sqrt(q.shape[-2])
            freqs = module.compute_cis(end_x=side, end_y=side).to(q.device)
            rope = k.size(-2) - num_k_exclude_rope
            q, k_rope = apply_rotary_enc(q, k[:, :, :rope], freqs_cis=freqs, repeat_freqs_k=module.rope_k_repeat)
            k = torch.cat((k_rope, k[:, :, rope:]), dim=2)
            records, rest = divmod(rope, TOKENS)
            assert rest == 0 and records >= 1 and num_k_exclude_rope >= 4 and num_k_exclude_rope % 4 == 0
            bounds = [(0, 0, TOKENS)]
            for i in range(1, records):  # oldest first; the last record is the previous frame
                bounds.append((7 - (records - i), i * TOKENS, (i + 1) * TOKENS))
            bounds += [(7, rope, rope + 4), (8, rope + 4, k.size(-2))]
            per_query = torch.full((q.shape[-2], len(SEGMENTS)), float('nan'), device=q.device)
            scale = 1 / math.sqrt(q.shape[-1])
            for lo in range(0, q.shape[-2], 1024):
                p = torch.softmax(q[:, :, lo:lo + 1024] @ k.transpose(-1, -2) * scale, dim=-1).mean((0, 1))
                for seg, a, b in bounds:
                    per_query[lo:lo + 1024, seg] = p[:, a:b].sum(-1)
            result = [per_query.mean(0)]
            result.append(per_query[region].mean(0) if region is not None and bool(region.any())
                          else torch.full((len(SEGMENTS),), float('nan'), device=q.device))
            return torch.stack(result).cpu().numpy()

    @contextmanager
    def measure(self, video, obj):
        rows, ctx = {}, {}
        prepare = self.model._prepare_memory_conditioned_features
        meter = self

        def region(frame):
            item = video.labels(frame)
            if item is None:
                return None
            label, void = item
            mask = torch.as_tensor((label == obj) & ~void, dtype=torch.float32)[None, None]
            return (F.interpolate(mask, (64, 64), mode='area') >= .5).flatten().cuda()

        def wrapped(*args, **kwargs):
            ctx['frame'], ctx['layer'] = kwargs['frame_idx'], 0
            ctx['region'] = region(kwargs['frame_idx']) if not kwargs['is_init_cond_frame'] else None
            return prepare(*args, **kwargs)

        def forward(module, q, k, v, num_k_exclude_rope=0):
            frame, layer = ctx['frame'], ctx['layer']
            assert meter.modules[layer] is module, 'layer order'
            rows.setdefault(frame, [None] * len(meter.modules))[layer] = meter.shares(
                module, q, k, num_k_exclude_rope, ctx['region'])
            ctx['layer'] += 1
            return type(module).forward(module, q, k, v, num_k_exclude_rope)

        self.model._prepare_memory_conditioned_features = wrapped
        for m in self.modules:
            m.forward = MethodType(forward, m)
        try:
            yield rows
        finally:
            del self.model._prepare_memory_conditioned_features
            for m in self.modules:
                del m.forward
        assert all(all(x is not None for x in r) for r in rows.values()), 'missing layer call'


def pack(rows, frames):
    return np.stack([np.stack(rows[f]) for f in frames]).astype(np.float32)  # [frames, layers, 2, segments]


def references(group, case):
    name = f"{case['video']}_{case['object']}.json"
    six = json.loads((SIX / group / 'small-to-large/cases' / name).read_text())['switches']
    t19 = json.loads((T19 / group / 'small-to-large/cases' / name).read_text())['switches']
    path = PROMPT / group / name
    one = json.loads(path.read_text())['results'] if path.exists() else {}
    out = {}
    for label in case['switches']:
        out[label] = dict(target=t19[label]['base'], TT=six[label]['transformer'], a2=t19[label]['a2'],
                          method1=one[label]['native_prompt_spatial'] if label in one else None)
    return out


def same(a, b):
    return b is None or (a['n'] == b['n'] and all(abs(a[k] - b[k]) < 1e-9 for k in ('J', 'F')))


def evaluate(group, case, small, large, sources, metrics, meter, smoke=False):
    video = Video(DATASETS[group], case['video'])
    obj, start, end = case['object'], case['start'], case['end']
    switches = case['switches']
    refs = references(group, case)
    with meter.measure(video, obj) as target_rows:
        t_scores, t_states, _ = rollout(large, video, obj, start, end, {start}, metrics)
    native = t_states[start]
    cond = native.is_conditioning[0, 0] & native.validity[0, 0]
    assert native.frame_indices[native.is_conditioning & native.validity].tolist() == [start]
    native_prompt = native.spatial_memory[0, 0, cond][0]
    _, states, _ = rollout(small, video, obj, start, max(switches.values()), set(switches.values()), metrics)
    arrays, report = {}, {}
    for label, switch in switches.items():
        s = states[switch]
        stop = min(end, switch + SMOKE_FRAMES) if smoke else end
        frames = list(range(switch + 1, stop + 1))
        tt = assemble('TT', ('tf',) * 4, sources, s, s)
        canon = {'TT': tt, 'method1': replace_prompt(tt, native_prompt),
                 'a2': assemble('a2', ('arm_a2',) * 4, sources, s, s)}
        row = {}
        all_frames = list(range(switch + 1, end + 1))
        score = summarize(t_scores, all_frames)
        row['target'] = dict(score=score, reproduced=same(score, refs[label]['target']))
        arrays[f'{label}/target'] = pack(target_rows, frames)
        for arm, state in canon.items():
            with meter.measure(video, obj) as rows:
                scores = continuations(large, video, [(arm, state, [])], switch, obj, stop, metrics)[arm]
            score = summarize(scores, frames)
            ref = refs[label][arm]
            row[arm] = dict(score=score, reproduced=None if smoke else same(score, ref))
            if smoke:  # the first SMOKE_FRAMES frames must match the stored per-frame trace
                row[arm]['reproduced'] = 'checked in smoke()'
            arrays[f'{label}/{arm}'] = pack(rows, frames)
        report[label] = dict(switch=switch, frames=[frames[0], frames[-1]], arms=row)
    return arrays, report


def select():
    cohorts = json.loads((HERE / 'cohorts.json').read_text())
    cases = [('paper-puma', c) for c in cohorts['paper-puma']['cases']]
    fail, ok = [], []
    for c in cohorts['full-m3']['cases']:
        r = json.loads((SIX / 'full-m3/small-to-large/cases' / f"{c['video']}_{c['object']}.json").read_text())
        (fail if r['switches']['50']['base']['JF'] - r['switches']['50']['transformer']['JF'] >= .1 else ok).append(c)
    rng = random.Random(7)
    picked = rng.sample(fail, M3_PER_GROUP) + rng.sample(ok, M3_PER_GROUP)
    cases += [('full-m3', c) for c in picked]
    return cases


def models():
    def build(size, suffix):
        return build_sam2_video_predictor(f'configs/sam2.1/sam2.1_hiera_{suffix}.yaml',
                                          str(CHECKPOINTS / f'sam2.1_hiera_{size}.pt'), device='cuda')
    metrics, reason = load_official_metrics()
    if metrics is None:
        raise RuntimeError(reason)
    return build('small', 's'), build('large', 'l'), Sources(torch.device('cuda')), metrics


def smoke():
    small, large, sources, metrics = models()
    meter = Meter(large)
    group, video, obj = SMOKE
    case = next(c for c in json.loads((HERE / 'cohorts.json').read_text())[group]['cases']
                if c['video'] == video and c['object'] == obj)
    started = time.monotonic()
    arrays, report = evaluate(group, case, small, large, sources, metrics, meter, smoke=True)
    seconds = time.monotonic() - started
    # Hook must not change tracking: compare the first frames of each arm with the stored traces.
    name = f'{video}_{obj}.json'
    six = json.loads((SIX / group / 'small-to-large/cases' / name).read_text())['switches']
    t19 = json.loads((T19 / group / 'small-to-large/cases' / name).read_text())['switches']
    one = json.loads((PROMPT / group / name).read_text())['results']
    for label, r in report.items():
        traces = dict(TT=six[label]['trace']['transformer'], a2=t19[label]['trace']['a2'],
                      method1=one[label]['trace']['native_prompt_spatial'])
        n = r['frames'][1] - r['frames'][0] + 1
        for arm, trace in traces.items():
            got = r['arms'][arm]['score']
            kept = [x for x in trace[:n] if x is not None]  # stored traces hold per-frame J
            want = sum(kept) / len(kept)
            print('smoke', label, arm, 'J', got['J'], 'stored', want)
            assert got['n'] == len(kept) and abs(got['J'] - want) < 1e-9, arm
        assert r['arms']['target']['reproduced'], 'target rollout changed'
    for key, a in arrays.items():
        total = np.nansum(a[:, :, 0, :], axis=-1)
        assert np.allclose(total, 1, atol=1e-3), (key, total.min(), total.max())
        print(key, a.shape, 'mean share all-queries', dict(zip(SEGMENTS, np.round(np.nanmean(a[:, :, 0], (0, 1)), 4))))
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    print(json.dumps(dict(seconds=seconds, peak_gib=peak)))


def run(worker, workers):
    small, large, sources, metrics = models()
    meter = Meter(large)
    cases = select()
    order = sorted(cases, key=lambda gc: -(gc[1]['end'] - gc[1]['start']))
    for i, (group, case) in enumerate(order):
        if i % workers != worker:
            continue
        path = OUT / group / f"{case['video']}_{case['object']}"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.with_suffix('.json').exists():
            continue
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            started = time.monotonic()
            with torch.inference_mode():
                arrays, report = evaluate(group, case, small, large, sources, metrics, meter)
            np.savez_compressed(path.with_suffix('.npz'), **arrays)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(case=case, segments=SEGMENTS, switches=report,
                                           seconds=time.monotonic() - started), indent=1))
            tmp.replace(path.with_suffix('.json'))
            print('done', group, path.name, round(time.monotonic() - started), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('smoke', 'run'))
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.45)
    if args.action == 'smoke':
        smoke()
    else:
        run(args.worker, args.workers)


if __name__ == '__main__':
    main()
