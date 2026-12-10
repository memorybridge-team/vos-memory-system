"""Switch cost of method 1 against the translator (TT), Small -> Large.

TT: translate the Small state at the switch and inject it into a fresh Large state.
Method 1: the same, plus reading the initial RGB and GT mask, re-encoding the
initial frame with Large (image encoder + memory encoder) and replacing the
conditioning record. Both end when Large is ready to process switch+1
(injection and preflight), as in section 4.3 of the final report.
Time per stage is bracketed by torch.cuda.synchronize(). GPU memory is the peak
allocation during the switch minus the allocation just before it.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import statistics
import time

import numpy as np
import torch

import experiment as base
from followup_methods import replace_prompt
from jf_eval import fresh
from unseen_eval import Frames
from vos_memory_inspector.sam2_state import inject_sam2_canonical_state

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'runs/switch-cost-20261208'
COMPARE = HERE / 'runs/prompt-compare'
REPEATS = 3
TRACK_FRAMES = 6
SMOKE = [('paper-puma', 'eye_area', 1, '25'), ('paper-puma', 'couple_1_face', 1, '25'),
         ('full-m3', '0005_open_cup_7', 1, '50')]
SMOKE_FRAMES = 16


class NoMetrics:
    """Small rollout only needs the state at the switch; scores are not used."""
    @staticmethod
    def db_eval_iou(*args):
        return 0.0

    @staticmethod
    def db_eval_boundary(*args):
        return 0.0


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def translate(sources, source):
    return base.assemble('TT', ('tf',) * 4, sources, source, source)


def reencode(large, video, obj, start):
    """Read the initial JPEG and GT mask, then Large image encoder + memory encoder."""
    mask = video.labels(start)[0] == obj
    state = fresh(large, Frames(video, large.image_size))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        large.add_new_mask(state, frame_idx=start, obj_id=1, mask=torch.as_tensor(mask, dtype=torch.bool))
        large.propagate_in_video_preflight(state)
    record = state['output_dict_per_obj'][0]['cond_frame_outputs'][start]['maskmem_features'][0]
    return record.cpu(), mask


def inject(large, video, canonical):
    state = fresh(large, Frames(video, large.image_size))
    inject_sam2_canonical_state(canonical, predictor=large, inference_state=state)
    large.propagate_in_video_preflight(state)
    return state


def run_arm(arm, large, sources, video, obj, start, source):
    """One timed switch. Returns stage times (ms), peak extra GPU bytes, state and canonical."""
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    times = {}
    t0 = sync()
    canonical = translate(sources, source)
    t1 = sync()
    times['translate'] = 1e3 * (t1 - t0)
    if arm == 'method1':
        record, _ = reencode(large, video, obj, start)
        canonical = replace_prompt(canonical, record)
        t2 = sync()
        times['reencode'] = 1e3 * (t2 - t1)
        t1 = t2
    state = inject(large, video, canonical)
    t3 = sync()
    times['inject'] = 1e3 * (t3 - t1)
    times['total'] = 1e3 * (t3 - t0)
    peak = torch.cuda.max_memory_allocated() - before
    return times, peak, state, canonical


def frame_time(large, state, switch, end):
    """Median time of Large tracking frames 2..TRACK_FRAMES after the switch."""
    steps = min(TRACK_FRAMES, end - switch)
    if steps < 2:
        return None
    out = []
    with torch.autocast('cuda', dtype=torch.bfloat16):
        generator = large.propagate_in_video(state, start_frame_idx=switch + 1, max_frame_num_to_track=steps - 1)
        try:
            while True:
                t0 = sync()
                next(generator)
                out.append(1e3 * (sync() - t0))
        except StopIteration:
            pass
    return statistics.median(out[1:])


def measure_switch(large, sources, video, obj, start, end, switch, source):
    for arm in ('TT', 'method1'):  # warm-up, discarded
        run_arm(arm, large, sources, video, obj, start, source)
    runs = {'TT': [], 'method1': []}
    for i in range(REPEATS):
        order = ('TT', 'method1') if i % 2 == 0 else ('method1', 'TT')
        for arm in order:
            times, peak, state, canonical = run_arm(arm, large, sources, video, obj, start, source)
            runs[arm].append(dict(ms=times, peak_bytes=peak))
            if arm == 'TT' and i == REPEATS - 1:
                tracking = frame_time(large, state, switch, end)
                state_bytes = canonical.spatial_memory.nbytes + canonical.object_pointer.nbytes
            del state, canonical
    row = {'runs': runs, 'large_frame_ms': tracking, 'translated_state_bytes': state_bytes}
    for arm, items in runs.items():
        row[arm] = {k: statistics.median(r['ms'][k] for r in items) for k in items[0]['ms']}
        row[arm]['peak_bytes'] = max(r['peak_bytes'] for r in items)
    return row


def prompt_bytes(video, obj, start):
    mask = video.labels(start)[0] == obj
    return dict(jpeg=os.path.getsize(video.frames[start]), mask_png=os.path.getsize(video.masks[start]),
                mask_bitpacked=int(np.packbits(mask).nbytes), mask_shape=list(mask.shape))


def run_case(group, case, small, large, sources):
    video = base.Video(base.DATASETS[group], case['video'])
    obj, start, end = case['object'], case['start'], case['end']
    switches = case['switches']
    _, states, _ = base.rollout(small, video, obj, start, max(switches.values()), set(switches.values()), NoMetrics)
    result = dict(case=case, prompt=prompt_bytes(video, obj, start), switches={})
    for label, switch in switches.items():
        result['switches'][label] = measure_switch(large, sources, video, obj, start, end, switch, states[switch])
    return result, states


def smoke(manifest, small, large, sources, metrics):
    out = {}
    for group, name, obj, label in SMOKE:
        case = next(c for c in manifest[group]['cases'] if c['video'] == name and c['object'] == obj)
        started = time.monotonic()
        result, states = run_case(group, case, small, large, sources)
        seconds = time.monotonic() - started
        video = base.Video(base.DATASETS[group], name)
        start, end, switch = case['start'], case['end'], case['switches'][label]
        source = states[switch]
        tt = translate(sources, source)
        record, _ = reencode(large, video, obj, start)
        method1 = replace_prompt(tt, record)
        # The re-encoded record must equal the one test18 used for method 1.
        _, native, _ = base.rollout(large, video, obj, start, start, {start}, NoMetrics)
        cond = native[start].is_conditioning[0, 0] & native[start].validity[0, 0]
        reference_record = native[start].spatial_memory[0, 0, cond][0]
        record_equal = torch.equal(record.to(reference_record.dtype), reference_record)
        # States must reproduce the stored test18 traces.
        last = min(end, switch + SMOKE_FRAMES)
        frames = list(range(switch + 1, last + 1))
        scores = base.continuations(large, video, [('TT', tt, []), ('native_prompt_spatial', method1, [])],
                                    switch, obj, last, metrics)
        stored = base.read(COMPARE / group / f'{name}_{obj}.json')['results'][label]['trace']
        diffs = {}
        for arm in ('TT', 'native_prompt_spatial'):
            got = [scores[arm][f][0] if f in scores[arm] else None for f in frames]
            want = stored[arm][:len(frames)]
            assert [g is None for g in got] == [w is None for w in want], (name, arm)
            diffs[arm] = max((abs(g - w) for g, w in zip(got, want) if g is not None), default=0.0)
        out[f'{name}_{obj}'] = dict(seconds=seconds, record_equal=record_equal, trace_max_abs_diff=diffs,
                                    frames_checked=len(frames), result=result)
        print(json.dumps({name: dict(seconds=round(seconds, 1), record_equal=record_equal, trace_diff=diffs,
                                     TT=result['switches'][label]['TT'], method1=result['switches'][label]['method1'],
                                     large_frame_ms=result['switches'][label]['large_frame_ms'])}), flush=True)
    return out


def environment(hashes):
    return dict(hashes=hashes, torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), repeats=REPEATS,
                script=base.digest(Path(__file__)))


def summary(manifest):
    def pct(values, q):
        values = sorted(values)
        return float(np.percentile(values, q))
    report = {}
    for group in base.DATASETS:
        rows, prompts = [], []
        for case in manifest[group]['cases']:
            r = base.read(OUTPUT / group / f"{case['video']}_{case['object']}.json")
            rows.extend(r['switches'].values())
            prompts.append(r['prompt'])
        g = {'switches': len(rows)}
        for arm in ('TT', 'method1'):
            g[arm] = {k: {'p50': pct([r[arm][k] for r in rows], 50), 'p95': pct([r[arm][k] for r in rows], 95)}
                      for k in rows[0][arm]}
        g['method1_minus_TT_ms'] = {q: pct([r['method1']['total'] - r['TT']['total'] for r in rows], q) for q in (50, 95)}
        frame = [r['large_frame_ms'] for r in rows if r['large_frame_ms'] is not None]
        g['large_frame_ms'] = {'p50': pct(frame, 50), 'p95': pct(frame, 95), 'n': len(frame)}
        g['bytes'] = {k: {'median': pct([p[k] for p in prompts], 50), 'max': max(p[k] for p in prompts)}
                      for k in ('jpeg', 'mask_png', 'mask_bitpacked')}
        g['bytes']['translated_state'] = {'median': pct([r['translated_state_bytes'] for r in rows], 50),
                                          'max': max(r['translated_state_bytes'] for r in rows)}
        report[group] = g
    base.save(OUTPUT / 'summary.json', report)
    print(json.dumps(report, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('smoke', 'run', 'summary'))
    args = parser.parse_args()
    manifest, hashes = base.preflight()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.action == 'summary':
        summary(manifest)
        return
    def model(size, suffix):
        return base.build_sam2_video_predictor(f'configs/sam2.1/sam2.1_hiera_{suffix}.yaml',
                                               str(base.CHECKPOINTS / f'sam2.1_hiera_{size}.pt'), device='cuda')
    small, large = model('small', 's'), model('large', 'l')
    sources = base.Sources(torch.device('cuda'))
    with torch.inference_mode():
        if args.action == 'smoke':
            metrics, reason = base.load_official_metrics()
            if metrics is None:
                raise RuntimeError(reason)
            result = smoke(manifest, small, large, sources, metrics)
            base.save(OUTPUT / 'smoke.json', dict(environment=environment(hashes), result=result))
            ok = all(r['record_equal'] and max(r['trace_max_abs_diff'].values()) < 1e-9 for r in result.values())
            print('smoke PASS' if ok else 'smoke FAIL', flush=True)
            return
        assert (OUTPUT / 'smoke.json').exists(), 'run the smoke first'
        base.save(OUTPUT / 'environment.json', environment(hashes))
        for group in base.DATASETS:
            for case in manifest[group]['cases']:
                path = OUTPUT / group / f"{case['video']}_{case['object']}.json"
                if path.exists():
                    continue
                started = time.monotonic()
                result, _ = run_case(group, case, small, large, sources)
                base.save(path, result)
                print(f'done {group} {path.stem} seconds={time.monotonic() - started:.1f}', flush=True)


if __name__ == '__main__':
    main()
