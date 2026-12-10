"""Prompt-only restart arm and the pre-registered decision report for method 1.

Method 1 (native_prompt_spatial) and TT are produced by prompt_compare.py.
This script adds RESTART: Large starts at the switch from the initial frame and
its ground-truth mask alone, with no translated record. The report merges both
result sets and applies the gates fixed in protocol.json before any result was read.
"""
import argparse
from collections import defaultdict
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

import experiment as base
from followup import record_scores, summarize

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'runs/prompt-restart-20261204'
COMPARE = HERE / 'runs/prompt-compare'
ARM = 'restart'
# 12-03 prune smoke cases; the smoke checks OLV reproduction on their first 16 frames.
SMOKE_CASES = [('paper-puma', 'eye_area', 1, '25'), ('paper-puma', 'couple_1_face', 1, '25'),
               ('paper-puma', 'chair', 1, '25')]
SMOKE_FULL = ('full-m3', '0005_open_cup_7', 1)
SMOKE_FRAMES = 16

PROTOCOL = {
    'question': 'Does re-encoding the initial prompt with Large (method 1) beat the translator (TT), '
                'match original_last_visible (OLV), and does translated memory still add over a prompt-only restart?',
    'arms': {'TT': 'prompt-compare TT (copied from test18 baseline)',
             'native_prompt_spatial': 'method 1, prompt-compare',
             'restart': 'this script: Large from initial RGB + GT mask only, no translated records',
             'OLV': 'six-direction reference original_last_visible'},
    'primary_dataset': 'full-m3',
    'Q1_adopt_method1_all_required': [
        'full-m3 all: native_prompt_spatial - TT mean >= +2.0 and 95% CI lower > 0',
        'paper-puma all: native_prompt_spatial - TT mean > 0',
        'both datasets: count of 10-point and 20-point failures (target - arm >= threshold) <= TT count',
        'both datasets both_tracked: native_prompt_spatial - TT mean >= -0.5',
        'both datasets time bin 301+: native_prompt_spatial - TT mean >= -0.5; '
        'if the bin has fewer than 10 cases it is reported as not evaluable and does not block',
    ],
    'Q2_method1_vs_OLV': 'full-m3: native_prompt_spatial - OLV 95% CI lower >= -1.0 -> prefer method 1, else OLV',
    'Q3_translated_memory': 'full-m3: native_prompt_spatial - restart 95% CI lower > 0 -> translated memory adds value; '
                            'otherwise no evidence that it does',
    'subsets': {'both_tracked': 'test18 definition',
                'source_lost': 'object visible at switch and switch+1 and Source-only J at switch+1 < 0.5'},
    'statistics': 'paired per switch case, video-cluster bootstrap 5000, seed 7, case-weighted ratio of sums',
    'multiplicity': 'three separate pre-specified questions; no correction; not a single confirmatory test',
    'data_status': 'PUMaVOS and M3-VOS were evaluated many times before; exploratory, not holdout evidence',
}


def runner_hash():
    source = '\n'.join(inspect.getsource(fn) for fn in (run_case, restart_scores))
    return hashlib.sha256((json.dumps(ARM) + source).encode()).hexdigest()


def hashes_now():
    manifest, hashes = base.preflight()
    hashes['base_runner'] = hashes.pop('runner')
    hashes['runner'] = runner_hash()
    return manifest, hashes


def restart_scores(large, video, obj, start, switch, end, metrics, prompts):
    return base.continuations(large, video, [(ARM, None, prompts)], switch, obj, end, metrics)[ARM]


def run_case(group, case, baseline_hashes, large, metrics):
    obj, start, end = case['object'], case['start'], case['end']
    video = base.Video(base.DATASETS[group], case['video'])
    assert (obj, start, end) in video.objects()
    reference = base.read(base.reference(group, case))['switches']
    baseline = base.load_case(base.case_path(group, case), baseline_hashes, case)
    prompt = [(start, video.labels(start)[0] == obj)]
    result = {}
    for label, switch in case['switches'].items():
        old, ref = baseline[label], reference[label]
        frames = list(range(switch + 1, end + 1))
        row = dict(scored=old['scored'], trace={}, trace_F={})
        gt = [video.labels(f) for f in (switch, switch + 1)]
        row['visible_at_switch'] = bool(all(x is not None and np.any((x[0] == obj) & ~x[1]) for x in gt))
        row['source_next_J'] = ref['trace']['small'][0]
        scores = restart_scores(large, video, obj, start, switch, end, metrics, prompt)
        record_scores(row, ARM, scores, frames)
        assert row[ARM]['n'] == old['TT']['n'] == ref['base']['n'], (case, label)
        result[label] = row
    return result


def smoke(baseline_hashes, small, large, metrics, manifest):
    """OLV reproduction through the same restart code path, then one full-video case."""
    out = {}
    for group, name, obj, label in SMOKE_CASES:
        case = next(c for c in manifest[group]['cases'] if c['video'] == name and c['object'] == obj)
        start, switch = case['start'], case['switches'][label]
        video = base.Video(base.DATASETS[group], name)
        _, _, anchors = base.rollout(small, video, obj, start, switch, {switch}, metrics)
        last_frame, last_mask = anchors[switch]
        end = min(case['end'], switch + SMOKE_FRAMES)
        frames = list(range(switch + 1, end + 1))
        first = (start, video.labels(start)[0] == obj)
        two = [first] + ([(last_frame, last_mask)] if last_frame != start else [])
        olv = restart_scores(large, video, obj, start, switch, end, metrics, two)
        expected = base.read(base.reference(group, case))['switches'][label]['trace']['original_last_visible']
        for i, f in enumerate(frames):
            assert (f in olv) == (expected[i] is not None), (name, f)
            if expected[i] is not None:
                assert abs(olv[f][0] - expected[i]) < 1e-9, (name, f, olv[f][0], expected[i])
        restart = restart_scores(large, video, obj, start, switch, end, metrics, [first])
        out[name] = {'OLV_reproduced_frames': len(frames),
                     'restart_16': base.summarize(restart, frames),
                     'OLV_16': base.summarize(olv, frames)}
        print(json.dumps({name: out[name]}), flush=True)
    group, name, obj = SMOKE_FULL
    case = next(c for c in manifest[group]['cases'] if c['video'] == name and c['object'] == obj)
    started = time.monotonic()
    out[name] = run_case(group, case, baseline_hashes, large, metrics)
    out[name + '_seconds'] = time.monotonic() - started
    return out


def report(manifest, hashes):
    compare_hashes = None
    output = {}
    for group in base.DATASETS:
        by_video = defaultdict(list)
        for case in manifest[group]['cases']:
            stem = f"{case['video']}_{case['object']}"
            compare = base.read(COMPARE / group / f'{stem}.json')
            assert compare['case'] == case
            compare_hashes = compare_hashes or compare['hashes']
            assert compare['hashes'] == compare_hashes, stem
            restart = base.load_case(OUTPUT / group / f'{stem}.json', hashes, case)
            reference = base.read(base.reference(group, case))['switches']
            for label, row in compare['results'].items():
                extra = restart[label]
                assert extra['scored'] == row['scored']
                merged = dict(row)
                merged[ARM] = extra[ARM]
                merged['trace'] = dict(row['trace'], **extra['trace'])
                merged['trace_F'] = dict(row['trace_F'], **extra['trace_F'])
                merged['OLV'] = reference[label]['original_last_visible']
                merged['source_lost'] = extra['visible_at_switch'] and (extra['source_next_J'] or 0) < .5
                by_video[case['video']].append(merged)
        arms = ('TT', 'native_prompt_spatial', ARM)
        subsets = {'all': by_video,
                   'both_tracked': {v: [r for r in rs if r['both_tracked']] for v, rs in by_video.items()},
                   'source_lost': {v: [r for r in rs if r['source_lost']] for v, rs in by_video.items()}}
        group_out = {}
        for name, videos in subsets.items():
            videos = {v: rs for v, rs in videos.items() if rs}
            value = summarize(videos, arms) if videos else {}
            pairs = {'native_minus_OLV': ('native_prompt_spatial', 'OLV'),
                     'native_minus_restart': ('native_prompt_spatial', ARM),
                     'restart_minus_TT': (ARM, 'TT'), 'OLV_minus_TT': ('OLV', 'TT')}
            value['paired'] = {k: base.clustered_stats(videos, lambda r, a=a, b=b: 100 * (r[a]['JF'] - r[b]['JF']))
                               for k, (a, b) in pairs.items()} if videos else {}
            value['OLV'] = base.clustered_stats(videos, lambda r: 100 * r['OLV']['JF']) if videos else {}
            rows = [r for rs in videos.values() for r in rs]
            value['failure_counts'] = {str(t): {a: sum(100 * (r['target']['JF'] - r[a]['JF']) >= t for r in rows)
                                                for a in (*arms, 'OLV')} for t in (10, 20)}
            group_out[name] = value
        output[group] = group_out
    output['gates'] = gates(output)
    output['compare_hashes'] = compare_hashes
    base.save(OUTPUT / 'summary.json', dict(hashes=hashes, protocol=PROTOCOL, results=output))
    print(json.dumps(output['gates'], indent=2))


def gates(out):
    m3, puma = out['full-m3'], out['paper-puma']
    native = 'native_prompt_spatial'
    def bin301(d):
        b = d['all'][native]['time_bins']['301+']
        if b['n'] < 10:
            return {'evaluable': False, 'n': b['n'], 'pass': True}
        return {'evaluable': True, 'n': b['n'], 'minus_TT': b['minus_TT'], 'pass': b['minus_TT'] >= -.5}
    q1 = {
        'm3_gain': {'minus_TT': m3['all'][native]['minus_TT'], 'ci95': m3['all'][native]['ci95'],
                    'pass': m3['all'][native]['minus_TT'] >= 2 and m3['all'][native]['ci95'][0] > 0},
        'puma_direction': {'minus_TT': puma['all'][native]['minus_TT'],
                           'pass': puma['all'][native]['minus_TT'] > 0},
        'failures': {g: {t: {'native': d['all']['failure_counts'][t][native], 'TT': d['all']['failure_counts'][t]['TT'],
                             'pass': d['all']['failure_counts'][t][native] <= d['all']['failure_counts'][t]['TT']}
                         for t in ('10', '20')} for g, d in (('full-m3', m3), ('paper-puma', puma))},
        'both_tracked': {g: {'minus_TT': d['both_tracked'][native]['minus_TT'],
                             'pass': d['both_tracked'][native]['minus_TT'] >= -.5}
                         for g, d in (('full-m3', m3), ('paper-puma', puma))},
        'bin_301_plus': {'full-m3': bin301(m3), 'paper-puma': bin301(puma)},
    }
    q1['pass'] = bool(q1['m3_gain']['pass'] and q1['puma_direction']['pass']
                      and all(x['pass'] for g in q1['failures'].values() for x in g.values())
                      and all(x['pass'] for x in q1['both_tracked'].values())
                      and all(x['pass'] for x in q1['bin_301_plus'].values()))
    olv = m3['all']['paired']['native_minus_OLV']
    rst = m3['all']['paired']['native_minus_restart']
    return {'Q1_adopt_method1': q1,
            'Q2_prefer_method1_over_OLV': {**olv, 'pass': olv['ci95'][0] >= -1.0},
            'Q3_translated_memory_adds': {**rst, 'pass': rst['ci95'][0] > 0}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('protocol', 'smoke', 'run', 'summary'))
    args = parser.parse_args()
    manifest, hashes = hashes_now()
    _, baseline_hashes = base.preflight()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.action == 'protocol':
        path = OUTPUT / 'protocol.json'
        if path.exists():
            raise RuntimeError('protocol already fixed; do not rewrite it')
        base.save(path, dict(protocol=PROTOCOL, hashes=hashes,
                             written_before_reading_results=True,
                             compare_summary_exists=(COMPARE / 'summary.json').exists()))
        print('protocol saved', path)
        return
    assert (OUTPUT / 'protocol.json').exists(), 'save the protocol first'
    if args.action == 'summary':
        report(manifest, hashes)
        return
    torch.cuda.set_per_process_memory_fraction(.4)
    def model(size, suffix):
        return base.build_sam2_video_predictor(f'configs/sam2.1/sam2.1_hiera_{suffix}.yaml',
                                               str(base.CHECKPOINTS / f'sam2.1_hiera_{size}.pt'), device='cuda')
    large = model('large', 'l')
    metrics, reason = base.load_official_metrics()
    if metrics is None:
        raise RuntimeError(reason)
    if args.action == 'smoke':
        path = OUTPUT / 'smoke.json'
        if path.exists():
            raise RuntimeError('smoke already recorded')
        with torch.inference_mode():
            result = smoke(baseline_hashes, model('small', 's'), large, metrics, manifest)
        base.save(path, dict(hashes=hashes, result=result,
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                             cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES')))
        print('smoke PASS', flush=True)
        return
    for group in base.DATASETS:
        for case in manifest[group]['cases']:
            path = OUTPUT / group / f"{case['video']}_{case['object']}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.with_suffix('.lock').open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if path.exists():
                    base.load_case(path, hashes, case)
                    continue
                started = time.monotonic()
                with torch.inference_mode():
                    rows = run_case(group, case, baseline_hashes, large, metrics)
                base.save(path, dict(hashes=hashes, case=case, results=rows))
                print(f'done {group} {path.stem} seconds={time.monotonic() - started:.1f}', flush=True)


if __name__ == '__main__':
    main()
