"""Bounded hypothesis screen, not a main evaluation: 3 selected PUMA clips x 16 frames."""
from contextlib import ExitStack, contextmanager
from collections import defaultdict
from types import MethodType
from dataclasses import replace
import json
import os
from pathlib import Path
import time

import torch
import experiment as base
import followup_methods as methods
from vos_memory_inspector.sam2_state import canonicalize_sam2_inference_state
from followup import record_scores

OUT = Path(__file__).resolve().parent/'runs/prune-smoke-20261203'
SELECTION = [('eye_area', 1, '25', 'failure'),
             ('couple_1_face', 1, '25', 'failure'),
             ('chair', 1, '25', 'control')]
ARMS = ('TT', 'identity', 'native_prompt_spatial', 'feature_prompt',
        'prompt_half', 'prompt_quarter', 'prompt_double', 'translated_two_anchor',
        'native_two_anchor', 'native_two_spatial_TT_pointers')
FRAMES = 16

@contextmanager
def screen_bias(target, state, factor, steps):
    assert factor in (.25, .5, 1., 2.)
    expected=base.prompt_tokens(state).to(target.device)
    assert expected.shape[1]==4096
    counts=defaultdict(int)
    modules=[layer.cross_attn_image for layer in target.memory_attention.layers]
    assert all('forward' not in module.__dict__ for module in modules)
    def forward(module,q,k,v,num_k_exclude_rope=0):
        assert torch.equal(v[:,:4096],expected)
        counts[module]+=1
        return methods.biased_forward(module,q,k,v,num_k_exclude_rope,factor,4096)
    try:
        for module in modules:module.forward=MethodType(forward,module)
        yield
        assert len(counts)==len(modules) and set(counts.values())=={steps}
    finally:
        for module in modules:del module.forward

@contextmanager
def native_tensors(target, frames):
    captured={}
    original=target._run_single_frame_inference
    assert '_run_single_frame_inference' not in target.__dict__
    def wrapped(*args,**kwargs):
        result=original(*args,**kwargs)
        frame=kwargs['frame_idx']
        if frame in frames:
            compact,logits=result
            captured[frame]={'logits':logits.detach().cpu().clone(),
                'spatial':compact['maskmem_features'].detach().cpu().clone(),
                'pointer':compact['obj_ptr'].detach().cpu().clone()}
        return result
    target._run_single_frame_inference=wrapped
    try:
        yield captured
        assert set(captured)==set(frames)
    finally:
        del target._run_single_frame_inference

def main():
    manifest, hashes = base.preflight()
    hashes.update({name:base.digest(Path(__file__).resolve().parent/name)
                   for name in ('prune_smoke.py','followup.py','followup_methods.py')})
    hashes['feature_weights'] = base.digest(methods.FEATURE_WEIGHTS)
    hashes['feature_code'] = base.digest(methods.FEATURE_CODE)
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'results.json').exists():
        raise RuntimeError('Screen already completed; choose a new experiment, do not overwrite')
    base.save(OUT/'protocol.json',dict(selection=SELECTION,arms=ARMS,frames=FRAMES,
        purpose='outcome-selected mechanism/triage smoke, not generalization evidence',
        gate='both failure clips improve JF; their mean gain >=2 points; control gain >=-0.5',
        hashes=hashes,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES')))
    torch.cuda.set_per_process_memory_fraction(.75)
    small = base.build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_s.yaml',
        str(base.CHECKPOINTS/'sam2.1_hiera_small.pt'),device='cuda')
    target = base.build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_l.yaml',
        str(base.CHECKPOINTS/'sam2.1_hiera_large.pt'),device='cuda')
    metrics, reason = base.load_official_metrics()
    if metrics is None:
        raise RuntimeError(reason)
    sources=base.Sources(torch.device('cuda'))
    started=time.monotonic()
    rows=[]
    with torch.inference_mode():
        feature=methods.FeaturePrompt(target)
        for name,obj,label,role in SELECTION:
            case=next(c for c in manifest['paper-puma']['cases'] if c['video']==name and c['object']==obj)
            start,switch=case['start'],case['switches'][label]
            video=base.Video('pumavos',name)
            assert (obj,start,case['end']) in video.objects()
            with methods.capture_prompt_trunk(small) as cache:
                _,states,anchors=base.rollout(small,video,obj,start,switch,{switch},metrics)
            source=states[switch]
            spatial,pointers=sources.resolve('tf',source,source)
            tt=source.with_continuous(spatial_memory=spatial[None,None].bfloat16().cpu(),
                object_pointer=pointers[None,None].float().cpu(),
                presence_logits=source.presence_logits.clone(),
                positional_information={'policy':'regenerate_at_target'})
            cond=tt.is_conditioning[0,0]&tt.validity[0,0]
            assert int(cond.sum())==1
            predicted=feature.reconstruct(cache,target,video,obj,start)
            _,native_states,_=base.rollout(target,video,obj,start,start,{start},metrics)
            native=native_states[start]
            native_cond=native.is_conditioning[0,0]&native.validity[0,0]
            assert int(native_cond.sum())==1
            native_prompt=native.spatial_memory[0,0,native_cond][0]
            last_frame,last_mask=anchors[switch]
            assert last_frame==switch
            keep=tt.validity & ((tt.frame_indices==start)|(tt.frame_indices==last_frame))
            assert int(keep.sum())==2
            two=replace(tt,validity=keep.clone(),is_conditioning=keep.clone()).validate()
            assert torch.equal(two.spatial_memory,tt.spatial_memory)
            assert torch.equal(two.object_pointer,tt.object_pointer)
            masks=[(start,video.labels(start)[0]==obj)]
            if last_frame!=start:masks.append((last_frame,last_mask))
            frames=list(range(switch+1,min(case['end'],switch+FRAMES)+1))
            old=base.read(base.reference('paper-puma',case))['switches'][label]
            row=dict(video=name,object=obj,switch=switch,role=role,frames=frames,trace={},trace_F={},
                prompt_state_mse={
                    'TT':float((tt.spatial_memory[0,0,cond][0].float()-native_prompt.float()).square().mean()),
                    'feature_prompt':float((predicted.cpu().float()-native_prompt.float()).square().mean())})
            if role=='control':
                with native_tensors(target,frames) as uninterrupted:
                    native_scores,native_histories,_=base.rollout(target,video,obj,start,frames[-1],{switch},metrics)
                with native_tensors(target,frames) as restored:
                    injected=base.continuations(target,video,[('native',native_histories[switch],[])],switch,obj,frames[-1],metrics)['native']
                for f in frames:
                    assert injected[f]==native_scores[f],('native parity',name,f)
                    for key in ('logits','spatial','pointer'):
                        assert torch.equal(uninterrupted[f][key],restored[f][key]),(name,f,key,
                            float((uninterrupted[f][key].float()-restored[f][key].float()).abs().max()))
                row['native_history_parity']='exact lowres logits, spatial memory, pointers, J/F/visibility on 16 control frames'
                print('native-history parity PASS',flush=True)
            captured={}
            def capture_native(arm,inference_state,frame,mask):
                if frame==frames[0]:
                    captured['native']=canonicalize_sam2_inference_state(
                        inference_state,switch_frame=switch,strict=True)
            for arm in ARMS:
                state=tt
                prompts=[]
                if arm=='identity':state=methods.replace_prompt(tt,tt.spatial_memory[0,0,cond][0])
                elif arm=='native_prompt_spatial':state=methods.replace_prompt(tt,native_prompt)
                elif arm=='feature_prompt':state=methods.replace_prompt(tt,predicted)
                elif arm=='translated_two_anchor':state=two
                elif arm=='native_two_anchor':state,prompts=None,masks
                elif arm=='native_two_spatial_TT_pointers':
                    ns=captured['native'];a=two.spatial_memory.clone()
                    for f in (start,last_frame):
                        i=(two.validity[0,0] & (two.frame_indices[0,0]==f)).nonzero().flatten()
                        j=(ns.validity[0,0] & (ns.frame_indices[0,0]==f)).nonzero().flatten()
                        assert len(i)==len(j)==1
                        a[0,0,i[0]]=ns.spatial_memory[0,0,j[0]]
                    assert ns.frame_indices[ns.validity].tolist()==two.frame_indices[two.validity].tolist()
                    assert ns.is_conditioning[ns.validity].all() and two.is_conditioning[two.validity].all()
                    state=two.with_continuous(spatial_memory=a,object_pointer=two.object_pointer.clone(),
                        presence_logits=two.presence_logits.clone(),positional_information=two.positional_information)
                    assert torch.equal(state.object_pointer,tt.object_pointer)
                with ExitStack() as stack:
                    factors={'prompt_half':.5,'prompt_quarter':.25,'prompt_double':2.,'identity':1.}
                    if arm in factors:
                        stack.enter_context(screen_bias(target,tt,factors[arm],len(frames)))
                    scores=base.continuations(target,video,[(arm,state,prompts)],switch,obj,frames[-1],metrics,
                        after=capture_native if arm=='native_two_anchor' else None)[arm]
                record_scores(row,arm,scores,frames)
                if arm in ('TT','native_two_anchor'):
                    ref='transformer' if arm=='TT' else 'original_last_visible'
                    for i,f in enumerate(frames):
                        expected=old['trace'][ref][i]
                        assert (f in scores)==(expected is not None)
                        if expected is not None:assert abs(scores[f][0]-expected)<1e-9,(name,arm,f)
                print(json.dumps({'video':name,'arm':arm,'score':row[arm],'elapsed_s':time.monotonic()-started}),flush=True)
            assert row['TT']==row['identity']
            for key in ('trace','trace_F'):assert row[key]['TT']==row[key]['identity']
            assert row['TT']['n']==FRAMES
            base.save(OUT/(name+'.json'),row)
            rows.append(row)
        gates={}
        for arm in ARMS:
            ds=[100*(r[arm]['JF']-r['TT']['JF']) for r in rows if r['role']=='failure']
            control=[100*(r[arm]['JF']-r['TT']['JF']) for r in rows if r['role']=='control'][0]
            gates[arm]=dict(failure_deltas=ds,control_delta=control,
                pass_screen=all(d>0 for d in ds) and sum(ds)/len(ds)>=2 and control>=-.5)
        base.save(OUT/'results.json',dict(hashes=hashes,rows=rows,gates=gates,
            elapsed_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            warning='3 deliberately selected clips; early 16-frame outcome cannot establish long-horizon efficacy'))
        print(json.dumps(gates,indent=2),flush=True)

if __name__=='__main__':
    main()
