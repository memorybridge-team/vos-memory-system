"""Full-video prompt-only comparison on the existing Small→Large cohorts."""
import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
import time

import torch

import experiment as base
from followup import record_scores, summarize
from followup_methods import (
    FEATURE_CODE, FEATURE_WEIGHTS, FeaturePrompt, capture_prompt_trunk, replace_prompt,
)

OUTPUT = Path(__file__).resolve().parent / 'runs/prompt-compare'
ARMS = ('TT', 'native_prompt_spatial', 'feature_prompt')


def workload(case):
    return sum(case['end'] - switch for switch in case['switches'].values()) + .5 * (
        max(case['switches'].values()) - case['start'] + 1)


def evaluate(group, case, hashes, small, large, feature, sources, metrics):
    video = base.Video(base.DATASETS[group], case['video'])
    obj, start, end = (case[k] for k in ('object', 'start', 'end'))
    reference = base.read(base.reference(group, case))['switches']
    baseline = base.load_case(base.case_path(group, case), hashes, case)
    switches = case['switches']
    with capture_prompt_trunk(small) as cache:
        _, states, _ = base.rollout(small, video, obj, start, max(switches.values()),
                                    set(switches.values()), metrics)
    predicted = feature.reconstruct(cache, large, video, obj, start)
    _, native_states, _ = base.rollout(large, video, obj, start, start, {start}, metrics)
    native = native_states[start]
    cond = native.is_conditioning[0, 0] & native.validity[0, 0]
    assert native.frame_indices[native.is_conditioning & native.validity].tolist() == [start]
    native_prompt = native.spatial_memory[0, 0, cond][0]

    results = {}
    for label, switch in switches.items():
        source = states[switch]
        assert source.frame_indices[source.is_conditioning & source.validity].tolist() == [start]
        tt = base.assemble('TT', ('tf',) * 4, sources, source, source)
        original = baseline[label]
        assert original['trace']['TT'] == reference[label]['trace']['transformer']
        row = {k: original[k] for k in ('source', 'target', 'full_ridge', 'TT', 'both_tracked', 'scored')}
        row['native_two_anchor'] = reference[label]['original_last_visible']
        row['trace'] = {'TT': original['trace']['TT']}
        row['trace_F'] = {'TT': original['trace_F']['TT']}
        candidates = [(arm, replace_prompt(tt, prompt), []) for arm, prompt in
                      zip(ARMS[1:], (native_prompt, predicted))]
        scores = base.continuations(large, video, candidates, switch, obj, end, metrics)
        frames = list(range(switch + 1, end + 1))
        for arm in ARMS[1:]:
            record_scores(row, arm, scores[arm], frames)
            assert row[arm]['n'] == row['TT']['n']
        results[label] = row
    return results


def report(manifest, hashes):
    output = {}
    for group in base.DATASETS:
        by_video = defaultdict(list)
        for case in manifest[group]['cases']:
            path = OUTPUT / group / f"{case['video']}_{case['object']}.json"
            by_video[case['video']].extend(base.load_case(path, hashes, case).values())
        tracked = {v: [r for r in rows if r['both_tracked']] for v, rows in by_video.items()}
        for subset, videos in [('all', by_video), ('both_tracked', {v:r for v,r in tracked.items() if r})]:
            value = summarize(videos, ARMS)
            for arm in ARMS:
                value[arm]['delta_vs_source'] = base.clustered_stats(
                    videos, lambda r: 100 * (r[arm]['JF'] - r['source']['JF']))
            value['native_two_anchor'] = base.clustered_stats(
                videos, lambda r: 100 * r['native_two_anchor']['JF'])
            output.setdefault(group, {})[subset] = value
    base.save(OUTPUT / 'summary.json', output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('run', 'summary'))
    args = parser.parse_args()
    manifest, baseline_hashes = base.preflight()
    hashes = dict(baseline_hashes)
    for name in ('prompt_compare.py', 'followup.py', 'followup_methods.py'):
        hashes[name] = base.digest(Path(__file__).with_name(name))
    hashes['feature_code'] = base.digest(FEATURE_CODE)
    hashes['feature_weights'] = base.digest(FEATURE_WEIGHTS)
    if args.action == 'summary':
        report(manifest, hashes)
        return

    torch.cuda.set_per_process_memory_fraction(.75)
    def model(size, suffix):
        return base.build_sam2_video_predictor(
            f'configs/sam2.1/sam2.1_hiera_{suffix}.yaml',
            str(base.CHECKPOINTS / f'sam2.1_hiera_{size}.pt'), device='cuda')
    small, large = model('small', 's'), model('large', 'l')
    metrics, reason = base.load_official_metrics()
    if metrics is None:
        raise RuntimeError(reason)
    feature = FeaturePrompt(large)
    sources = base.Sources(torch.device('cuda'))
    for group in base.DATASETS:
        for case in sorted(manifest[group]['cases'], key=workload, reverse=True):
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
                print(f"start {group} {path.stem} work={workload(case):.1f}", flush=True)
                with torch.inference_mode():
                    rows = evaluate(group, case, baseline_hashes, small, large, feature, sources, metrics)
                base.save(path, dict(hashes=hashes, case=case, results=rows))
                print(f"done {group} {path.stem} work={workload(case):.1f} seconds={time.monotonic()-started:.2f}", flush=True)


if __name__ == '__main__':
    main()
