"""Short regression checks for follow-up routing and reporting, without a main run."""
from collections import defaultdict
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from sam2.modeling.sam.transformer import RoPEAttention, apply_rotary_enc
import followup as run
import followup_methods as methods
import experiment as base


def check_attention():
    torch.manual_seed(7)
    # Small CPU tensors test the exact logit intervention independently of GPU smoke.
    attention = RoPEAttention(embedding_dim=32,num_heads=2,kv_in_dim=64,
                              rope_k_repeat=True,feat_sizes=(2,2)).cpu().eval()
    q, k, v = torch.randn(1,4,32), torch.randn(1,10,64), torch.randn(1,10,64)
    with torch.inference_mode():
        original = attention(q,k,v,num_k_exclude_rope=2)
        identity = methods.biased_forward(attention,q,k,v,2,1.,4)
        torch.testing.assert_close(identity,original,rtol=0,atol=0)
        projected_q = attention._separate_heads(attention.q_proj(q),2)
        projected_k = attention._separate_heads(attention.k_proj(k),2)
        projected_v = attention._separate_heads(attention.v_proj(v),2)
        projected_q, projected_k[:,:,:8] = apply_rotary_enc(projected_q,projected_k[:,:,:8],
            freqs_cis=attention.freqs_cis,repeat_freqs_k=True)
        logits = projected_q @ projected_k.transpose(-1,-2) / projected_q.shape[-1]**.5
        probability = logits.softmax(-1)
        for factor in (.5,.25):
            mask = torch.zeros_like(logits)
            mask[...,:4] = torch.tensor(factor).log()
            changed = (logits+mask).softmax(-1)
            # Ratio between prompt and non-prompt weights must change by factor.
            ratio = (changed[...,0]/changed[...,4])/(probability[...,0]/probability[...,4])
            torch.testing.assert_close(ratio,torch.full_like(ratio,factor))
            expected = attention.out_proj(attention._recombine_heads(changed @ projected_v))
            actual = methods.biased_forward(attention,q,k,v,2,factor,4)
            torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
            assert not torch.equal(actual,original)
        # Patch restoration also holds if the caller fails inside the context.
        model = SimpleNamespace(device=torch.device('cpu'),memory_attention=SimpleNamespace(
            layers=[SimpleNamespace(cross_attn_image=attention)]))
        state = SimpleNamespace(is_conditioning=torch.ones(1,1,1,dtype=torch.bool),
            validity=torch.ones(1,1,1,dtype=torch.bool),spatial_memory=torch.zeros(1,1,1,64,64,64))
        try:
            with methods.prompt_bias(model,state,.5,1):
                raise ValueError('intentional restoration check')
        except ValueError:
            pass
        assert 'forward' not in attention.__dict__
    print('attention factor=1 exact; logit factors .5/.25; pointer exclusion; restoration PASS')


def check_summary(kind):
    def row(tt, candidate):
        metric = lambda x: dict(J=x,F=x,JF=x,n=2)
        r = dict(source=metric(.8),target=metric(.95),full_ridge=metric(.7),
                 trace={},trace_F={},both_tracked=True)
        for arm in methods.ARMS[kind]:
            score = tt if arm=='TT' else candidate
            base_scores = {2:(score,score,True),32:(score,score,True)}
            run.record_scores(r,arm,base_scores,list(range(1,33)))
        return r
    rows = {'a':[row(.6,.85)],'b':[row(.9,.6)]}
    summary = run.summarize(rows,methods.ARMS[kind])
    candidate=summary[methods.ARMS[kind][1]]
    assert abs(candidate['minus_TT']+2.5)<1e-10
    assert candidate['threshold20']['rescued']==candidate['threshold20']['new_failures']==1
    assert candidate['first30']['n']==2 and candidate['time_bins']['31-100']['n']==2
    assert candidate['time_bins']['301+']['n']==0
    assert summary['source']['jf']==80 and summary['target']['jf']==95
    assert run.summarize({},methods.ARMS[kind])['TT']['n']==0
    root=Path(__file__).resolve().parent/'runs'/('followup-'+kind)
    root.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=root,prefix='check-') as tmp:
        output=Path(tmp)
        cases=[dict(video=v,object=1,switches={'50':1}) for v in rows]
        manifest={g:dict(cases=cases) for g in base.DATASETS}
        for group in base.DATASETS:
            for c in cases:
                base.save(output/group/f"{c['video']}_1.json",dict(hashes={'runner':'synthetic'},case=c,
                    results={'50':rows[c['video']][0]}))
        with redirect_stdout(io.StringIO()):
            run.report(kind,output,manifest,{'runner':'synthetic'})
        result=base.read(output/'summary.json')['results']
        assert all(result[g][s]['TT']['n']==2 for g in base.DATASETS for s in ('all','both_tracked'))
    print(kind,'two-case summary, both subsets, first30/time bins, thresholds, empty cohorts PASS')


def check_saved_smokes():
    for kind in methods.ARMS:
        _, hashes = run.preflight(kind)
        record = base.read(run.ROOT/'runs'/('followup-'+kind)/'smoke.json')
        assert record['hashes'] == hashes
        for row in record['results'].values():
            identity = 'identity_feature' if kind == 'feature' else 'identity_bias'
            assert row[identity] == row['TT']
            for candidate in methods.ARMS[kind][1:]:
                assert row['trace'][candidate] != row['trace']['TT'], candidate
        print(kind, 'saved smoke hashes, identity, active candidate traces PASS')


def check_feature_encoder():
    # Diagnostic only: true Large features validate the cached encoder route.
    # These native features are never passed to the experimental feature_trunk3 arm.
    torch.cuda.set_per_process_memory_fraction(.4)
    with torch.inference_mode():
        target = base.build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_l.yaml',
            str(base.CHECKPOINTS/'sam2.1_hiera_large.pt'),device='cuda')
        feature = methods.FeaturePrompt(target)
        video = base.Video('m3vos',base.SMOKE[1])
        x = feature.library.prep(video.frames[0])
        real = feature.library.backbone(target,x)
        mask = video.labels(0)[0] == base.SMOKE[2]
        native = feature.library.cond_memory(target,x,real,None,mask,0,len(video.frames))
        blank = torch.zeros_like(x)
        reconstructed = feature.library.cond_memory(target,blank,feature.template,
            real['backbone_fpn'][-1],mask,0,len(video.frames))
        torch.testing.assert_close(reconstructed,native,rtol=0,atol=0)
    print('feature encoder native-top diagnostic: blank RGB/lower FPN exact memory equality PASS')


if __name__=='__main__':
    check_attention()
    for kind in methods.ARMS:
        check_summary(kind)
    check_saved_smokes()
    check_feature_encoder()
