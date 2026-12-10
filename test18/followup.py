"""Independent follow-up evaluations sharing test18's cohort and metrics."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch

import experiment as base
import followup_methods as methods

ROOT = Path(__file__).resolve().parent


def preflight(kind):
    manifest, hashes = base.preflight()
    hashes['base_runner'] = hashes.pop('runner')
    definitions = json.dumps({'arms': methods.ARMS, 'factors': methods.FACTORS}, sort_keys=True)
    source = '\n'.join(inspect.getsource(fn) for fn in
        (run_case, record_scores, methods.capture_prompt_trunk, methods.FeaturePrompt,
         methods.feature_library, methods.replace_prompt, methods.biased_forward, methods.prompt_bias))
    hashes['runner'] = hashlib.sha256((definitions + source).encode()).hexdigest()
    from sam2.modeling.sam import transformer
    hashes['attention_source'] = base.digest(Path(transformer.__file__))
    if kind == 'feature':
        hashes['feature_code'] = base.digest(methods.FEATURE_CODE)
        hashes['feature_weights'] = base.digest(methods.FEATURE_WEIGHTS)
    return manifest, hashes


def record_scores(row, arm, scores, frames):
    row[arm] = base.summarize(scores, frames)
    scored = [f in scores and scores[f][2] for f in frames]
    if arm == 'TT':
        row['scored'] = scored
    assert scored == row['scored']
    selected = [f for f, yes in zip(frames, scored) if yes]
    row[arm]['first30'] = base.summarize(scores, selected[:30])
    row['trace'][arm] = [scores[f][0] if f in scores else None for f in frames]
    row['trace_F'][arm] = [scores[f][1] if f in scores else None for f in frames]


def run_case(kind, group, case, small, target, sources, metrics, feature, smoke):
    obj, start, end = case['object'], case['start'], case['end']
    video = base.Video(base.DATASETS[group], case['video'])
    assert (obj, start, end) in video.objects()
    original = base.read(base.reference(group, case))
    switches = case['switches']
    with ExitStack() as stack:
        cache = stack.enter_context(methods.capture_prompt_trunk(small)) if feature else None
        _, states, _ = base.rollout(small, video, obj, start, max(switches.values()),
                                    set(switches.values()), metrics)
    prompt = feature.reconstruct(cache, target, video, obj, start) if feature else None
    result = {}
    for label, switch in switches.items():
        old = original['switches'][label]
        source = states[switch]
        assert source.frame_indices[source.is_conditioning & source.validity].tolist() == [start]
        # Resolve exactly once, just like test18's cached all-T assembly.
        spatial, pointers = sources.resolve('tf', source, source)
        tt = source.with_continuous(spatial_memory=spatial[None, None].bfloat16().cpu(),
            object_pointer=pointers[None, None].float().cpu(), presence_logits=source.presence_logits.clone(),
            positional_information={'policy': 'regenerate_at_target'})
        frames = list(range(switch+1, min(end, switch+3)+1 if smoke else end+1))
        row = dict(source=old['small'], target=old['base'], full_ridge=old['ridge'], trace={}, trace_F={})
        gt = [video.labels(f) for f in (switch, switch+1)]
        visible = all(x is not None and np.any((x[0] == obj) & ~x[1]) for x in gt)
        row['both_tracked'] = bool(visible and old['last_visible'] == switch and
            all((old['trace'][key][0] or 0) >= .5 for key in ('small', 'base')))
        arms = list(methods.ARMS[kind])
        if smoke:
            arms.append('identity_feature' if feature else 'identity_bias')
        for arm in arms:
            state = tt
            if arm == 'feature_trunk3':
                state = methods.replace_prompt(tt, prompt)
            if arm == 'identity_feature':
                cond = tt.is_conditioning[0, 0] & tt.validity[0, 0]
                state = methods.replace_prompt(tt, tt.spatial_memory[0, 0, cond][0])
            with ExitStack() as stack:
                if arm in methods.FACTORS:
                    stack.enter_context(methods.prompt_bias(target, tt, methods.FACTORS[arm], len(frames)))
                scores = base.continuations(target, video, [(arm, state, [])], switch, obj, frames[-1], metrics)[arm]
            if arm == 'TT':
                for i, frame in enumerate(frames):
                    expected = old['trace']['transformer'][i]
                    assert (frame in scores) == (expected is not None)
                    if expected is not None:
                        assert abs(scores[frame][0] - expected) < 1e-9
            record_scores(row, arm, scores, frames)
        if smoke:
            identity = arms[-1]
            assert row[identity] == row['TT']
            assert row['trace'][identity] == row['trace']['TT']
            assert row['trace_F'][identity] == row['trace_F']['TT']
            assert row['TT']['n'] == 3
            for key in ('source', 'target', 'full_ridge'):
                row.pop(key)  # reference summaries cover the full interval
        else:
            assert all(row[a]['n'] == old['base']['n'] for a in arms)
            assert all(abs(row['TT'][m]-old['transformer'][m]) < 1e-9 for m in ('J','F','JF'))
        result[label] = row
    return result


def summarize(by_video, arms):
    rows = [r for group in by_video.values() for r in group]
    result = {}
    for arm in (*arms, 'source', 'target', 'full_ridge'):
        score = base.clustered_stats(by_video, lambda r: 100*r[arm]['JF'])
        delta = base.clustered_stats(by_video, lambda r: 100*(r[arm]['JF']-r['TT']['JF']))
        value = dict(n=score['n'], jf=score['mean'], minus_TT=delta['mean'], ci95=delta['ci95'])
        for reference in ('source', 'target'):
            value['minus_'+reference] = base.clustered_stats(by_video,
                lambda r: 100*(r[arm]['JF']-r[reference]['JF']))['mean']
        for threshold in (10, 20):
            def failed(row, key):
                return 100*row['target']['JF']-100*row[key]['JF'] >= threshold
            rate = base.clustered_stats(by_video, lambda r: int(failed(r,arm)))
            difference = base.clustered_stats(by_video, lambda r: int(failed(r,arm))-int(failed(r,'TT')))
            value['threshold'+str(threshold)] = dict(rate=rate['mean'], delta=difference['mean'], ci95=difference['ci95'],
                rescued=sum(failed(r,'TT') and not failed(r,arm) for r in rows),
                new_failures=sum(failed(r,arm) and not failed(r,'TT') for r in rows))
        if arm in arms:
            value['first30'] = base.window_summary(by_video, arm, 'first30')
            value['time_bins'] = {name: base.window_summary(by_video,arm,bounds) for name,bounds in
                (('1-30',(1,30)),('31-100',(31,100)),('101-300',(101,300)),('301+',(301,None)))}
            deltas = [100*(r[arm]['JF']-r['TT']['JF']) for r in rows]
            value['delta_quantiles'] = np.percentile(deltas,[10,50,90]).tolist() if deltas else [None]*3
            value['abs_delta_gt10'] = sum(abs(d)>10 for d in deltas)
        result[arm] = value
    return result


def report(kind, output, manifest, hashes):
    result = {}
    for group in base.DATASETS:
        rows = defaultdict(list)
        for case in manifest[group]['cases']:
            path = output/group/f"{case['video']}_{case['object']}.json"
            rows[case['video']].extend(base.load_case(path,hashes,case).values())
        tracked = {v:[r for r in group if r['both_tracked']] for v,group in rows.items()}
        result[group] = {'all': summarize(rows,methods.ARMS[kind]),
                         'both_tracked': summarize(tracked,methods.ARMS[kind])}
    base.save(output/'summary.json',dict(hashes=hashes,results=result))
    print(json.dumps(result,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=methods.ARMS)
    parser.add_argument('action',choices=('preflight','smoke','run','summary'))
    args = parser.parse_args()
    manifest, hashes = preflight(args.kind)
    output = ROOT/'runs'/('followup-'+args.kind)
    if args.action == 'preflight':
        print(args.kind, 'preflight PASS', json.dumps(hashes,sort_keys=True))
        return
    if args.action == 'summary':
        report(args.kind,output,manifest,hashes)
        return
    output.mkdir(parents=True,exist_ok=True)
    smoke = args.action == 'smoke'
    with (output/'.run.lock').open('a') as lock, torch.inference_mode():
        fcntl.flock(lock,(fcntl.LOCK_EX if smoke else fcntl.LOCK_SH)|fcntl.LOCK_NB)
        torch.cuda.set_per_process_memory_fraction(.4)
        small = base.build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_s.yaml',
            str(base.CHECKPOINTS/'sam2.1_hiera_small.pt'),device='cuda')
        target = base.build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_l.yaml',
            str(base.CHECKPOINTS/'sam2.1_hiera_large.pt'),device='cuda')
        metrics, reason = base.load_official_metrics()
        if metrics is None:
            raise RuntimeError(reason)
        sources = base.Sources(torch.device('cuda'))
        feature = methods.FeaturePrompt(target) if args.kind == 'feature' else None
        for group in base.DATASETS:
            for case in manifest[group]['cases']:
                if smoke and (group,case['video'],case['object']) != base.SMOKE:
                    continue
                path = output/'smoke.json' if smoke else output/group/f"{case['video']}_{case['object']}.json"
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.with_suffix('.lock').open('a') as case_lock:
                    try:
                        fcntl.flock(case_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if path.exists() and not smoke:
                        base.load_case(path,hashes,case)
                        continue
                    results = run_case(args.kind,group,case,small,target,sources,metrics,feature,smoke)
                    base.save(path,dict(hashes=hashes,case=case,results=results))
                    print(args.kind,group,case['video'],case['object'],'PASS',flush=True)


if __name__ == '__main__':
    main()
