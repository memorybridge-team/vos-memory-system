"""Audit matched predictions, compare videos, and summarize isolated timing passes."""
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import fmean,median
import numpy as np

OUT=Path(__file__).resolve().parent
DATASETS=('MOSEv2','PUMaVOS','VOST')
LIVE=('small','base','restart','zero','learned')
METHODS=(*LIVE,'mean','shuffle')
KO=dict(small='Small 단독',base='Base 단독',restart='직전 마스크 재시작',zero='sensory 0 초기화',
        learned='학습형 sensory',mean='학습 Base 평균 상태',shuffle='공간 셔플 후 학습 변환')

def read(path):
    return json.loads(path.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def estimate(values):
    a=np.asarray(values,dtype=float)
    rng=np.random.default_rng(20261201)
    lo,hi=np.quantile(rng.choice(a,(10000,len(a))).mean(1),[.025,.975])
    return dict(mean=float(a.mean()),lo=float(lo),hi=float(hi),wins=int((a>1e-7).sum()),
                losses=int((a < -1e-7).sum()),ties=int((abs(a)<=1e-7).sum()),
                drop10=int((a<=-10).sum()))

def case_scores(case,data,cut):
    ids={str(o) for o,t in case['starts'].items() if t<=cut}
    assert set(map(str,data['ids']))==ids and set(data['frames'])==set(METHODS)
    ref=data['frames']['small']
    assert [f['t'] for f in ref]==list(range(cut+1,case['n']))
    output={}
    for method,frames in data['frames'].items():
        assert len(frames)==len(ref)
        jfs=[]
        vis=[]
        for a,b in zip(frames,ref):
            assert (a['t'],a['present'])==(b['t'],b['present'])
            assert set(a['jf'])==ids and set(map(str,a['present'])).issubset(ids)
            jfs.append([50*sum(a['jf'][o]) for o in sorted(ids)])
            vis.append([int(o) in a['present'] for o in sorted(ids)])
        a=np.array(jfs)
        v=np.array(vis)
        assert np.isfinite(a).all() and a.min()>=0 and a.max()<=100
        # All registered objects in a case share its complete scoring window.
        output[method]=dict(first=a[0].mean(),suffix=a.mean(),visible_part=(a*v).mean(),
                            absent_part=(a*~v).mean())
    return output

def writecsv(path,items):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)

def pretty(x):
    return f"{x['mean']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]"

def main():
    plan=read(OUT/'plan.json')
    sig=dict(plan=sha(OUT/'plan.json'),program=sha(OUT/'evaluate.py'),mean=sha(OUT/'mean.json'),
             kv=sha(OUT.parent/'best.pt'),sensory=sha(OUT.parent/'sensory-1x1/sensory.pt'),
             loader=sha(OUT/'prepare.py'))
    assert sig['kv']=='471c3f9bc8de1f4f44e1e0611633fda9cdec755b4fa186b014d8ea411c2b087d'
    assert sig['sensory']=='5e9a0738fbd21749c4c60d7fc3e595886bd7a1def56af57693c78129bd6d5efb'
    assert sha(OUT/'프로토콜.md')==plan['protocol']
    source=read(OUT/'source_audit.json')
    assert not source['test_ids_overlapping']
    full_audit=read(OUT/'all_frame_audit.json')
    assert full_audit['plan']==sig['plan']
    per=[];cost=[]; outcomes={}; costs={};gpu_counts=Counter()
    for case in plan['cases']:
        ds,vid=case['dataset'],case['video']
        for pct,cut in case['cuts'].items():
            name=f'{ds}--{vid}--{pct}.json'
            data=read(OUT/'raw'/name)
            gpu=data['signature']['gpu']
            expected=dict(**sig,dataset=ds,video=vid,pct=pct,cut=cut,gpu=gpu)
            assert data['signature']==expected
            metrics=case_scores(case,data,cut)
            outcomes[ds,vid,pct]=metrics
            for m in METHODS:
                per.append(dict(dataset=ds,video=vid,pct=pct,cut=cut,suffix_frames=case['n']-cut-1,
                                objects=len(data['ids']),method=m,**metrics[m]))
            if case['extra'] and pct=='50':
                timing=read(OUT/'timing'/name)
                assert timing['signature']==expected and timing['n']==case['n']-case['first']
                assert set(timing['trials'])==set(LIVE)
                gpu_counts[gpu]+=1
                for m,trials in timing['trials'].items():
                    assert len(trials)==3
                    for trial in trials:
                        assert trial['first_hash']==data['frames'][m][0]['hash']
                        assert trial['last_hash']==data['frames'][m][-1]['hash']
                        assert trial['seconds']>0 and trial['first_ms']>0
                    entry=dict(dataset=ds,video=vid,gpu=gpu,method=m,frames=timing['n'],
                               **{k:median(v[k] for v in trials) for k in ('first_ms','seconds','peak_mib','extra_mib')})
                    cost.append(entry)
                    costs[ds,vid,m]=entry
    assert len(outcomes)==len(list((OUT/'raw').glob('*.json')))==325
    assert sum(gpu_counts.values())==len(list((OUT/'timing').glob('*.json')))==24
    writecsv(OUT/'per_case.csv',per)
    writecsv(OUT/'cost_per_video.csv',cost)
    aggregate={}; cost_summary={}; secondary={}; sensitivity={}
    for ds in DATASETS:
        cases=[r for r in plan['cases'] if r['dataset']==ds]
        videos=[r['video'] for r in cases]
        subs=[r['video'] for r in cases if r['extra']]
        assert len(subs)==8
        def means(vids,pct='50'):
            return {m:{k:fmean(outcomes[ds,v,pct][m][k] for v in vids)
                       for k in ('first','suffix','visible_part','absent_part')} for m in METHODS}
        def delta(vids,ref,w):
            return [outcomes[ds,v,'50']['learned'][w]-outcomes[ds,v,'50'][ref][w] for v in vids]
        agg=dict(n=len(videos),frames=sum(r['n']-r['cuts']['50']-1 for r in cases),
                 objects=sum(sum(t<=r['cuts']['50'] for t in r['starts'].values()) for r in cases),
                 means=means(videos),paired={m:{w:estimate(delta(videos,m,w)) for w in ('first','suffix')}
                                            for m in METHODS if m!='learned'})
        aggregate[ds]=agg
        audit_rows={v:full_audit['rows'][ds+'/'+v] for v in videos}
        clean=[v for v,entry in audit_rows.items() if entry['matched']==0]
        groups=[sorted(set(g)&set(clean)) for g in full_audit['test_rgb_clusters'][ds]]
        groups=[g for g in groups if g]
        sensitivity[ds]=dict(remaining=len(clean),excluded=len(videos)-len(clean),
                            exact_rgb_cluster_count=len(groups),
                            matched_test_frames=sum(a['matched'] for a in audit_rows.values()),
                            clean_means=means(clean) if clean else {},
                            clean_paired={ref:estimate(delta(clean,ref,'suffix')) for ref in METHODS
                                          if ref!='learned' and clean},
                            cluster_equal={ref:estimate([fmean(delta(g,ref,'suffix')) for g in groups])
                                           for ref in ('zero','small') if groups})
        secondary[ds]={pct:means(subs,pct) for pct in ('25','50','75')}
        cost_summary[ds]={}
        for m in LIVE:
            items=[costs[ds,v,m] for v in subs]
            ms=[r['first_ms'] for r in items]
            cost_summary[ds][m]=dict(first_median=median(ms),first_p95=float(np.quantile(ms,.95)),
                fps=sum(r['frames'] for r in items)/sum(r['seconds'] for r in items),
                peak_mib=median(r['peak_mib'] for r in items))
    summary=dict(quality=aggregate,cost=cost_summary,cuts=secondary,sensitivity=sensitivity,
                 source_audit=source,gpu_timed_sequences=dict(gpu_counts),hashes=sig)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    lines=['# 보류·외부 영상에서의 Cutie 전환 결과','',
        '주소·값과 sensory 변환기의 가중치를 고정한 뒤 MOSEv2 내부 보류 183편, PUMaVOS 전체 24개 시퀀스, VOST 공식 val 70편을 평가했다. 전환 방법은 과거 Base 상태나 과거 RGB 재생을 사용하지 않는다. 중간 컷에서 등록된 객체가 평가 대상이다. [사전 프로토콜](프로토콜.md) · [고정 목록](plan.json)','',
        '| 방법 | MOSEv2 첫 출력 / 전체 | PUMaVOS 첫 출력 / 전체 | VOST 첫 출력 / 전체 |','|---|---:|---:|---:|']
    for m in METHODS:
        scores=[aggregate[ds]['means'][m] for ds in DATASETS]
        lines.append('| '+KO[m]+' | '+' | '.join(f"{x['first']:.2f} / {x['suffix']:.2f}" for x in scores)+' |')
    lines+=['','| 학습형 − 비교군, 전체 구간 J&F [영상 단위 95% 구간] | MOSEv2 | PUMaVOS | VOST |','|---|---:|---:|---:|']
    for m in ('zero','small','base','restart','mean','shuffle'):
        lines.append('| '+KO[m]+' 대비 | '+' | '.join(pretty(aggregate[ds]['paired'][m]['suffix']) for ds in DATASETS)+' |')
    lines+=['','## 전환 위험과 공간 정보','',
            '| 분할 | 영상·객체 / 영상·프레임 | Small보다 10점 이상 하락한 영상 | 0 초기화 대비 가시 / 부재 기여 |','|---|---:|---:|---:|']
    for ds in DATASETS:
        a=aggregate[ds]; v=a['means']
        lines.append(f"| {ds} | {a['objects']} / {a['frames']:,} | {a['paired']['small']['suffix']['drop10']}/{a['n']} | {v['learned']['visible_part']-v['zero']['visible_part']:+.2f} / {v['learned']['absent_part']-v['zero']['absent_part']:+.2f} |")
    lines+=['','가시·부재 기여분은 분모를 유지해 더하면 전체 차이가 된다. 사라진 객체를 비워 두는 효과와 재등장한 객체를 식별하는 능력은 구분해야 한다. 평균 상태는 학습 영상별 Base sensory 평균을 동일 가중치로 구해 모든 위치에 적용했다. 공간 셔플은 같은 객체 안에서 채널 벡터를 함께 섞어 그 분포를 보존한다. 셔플 저하는 정확한 위치의 중요성을 지지하며, 일부러 교란한 입력에 대한 민감성도 포함한다.','',
            '## 같은 8편에서의 전환 시점 변화','',
            '| 분할 | 학습형 전체 J&F, 25% / 50% / 75% | Small 대비, 25% / 50% / 75% |','|---|---:|---:|']
    for ds in DATASETS:
        vals=[secondary[ds][p] for p in ('25','50','75')]
        lines.append('| '+ds+' | '+' / '.join(f"{v['learned']['suffix']:.2f}" for v in vals)+' | '+' / '.join(f"{v['learned']['suffix']-v['small']['suffix']:+.2f}" for v in vals)+' |')
    lines+=['','컷별로 평가하는 후반 프레임과 등록 객체가 바뀔 수 있다. 이 표로 최적 전환 시점을 학습하거나 선택하지 않았다.','',
           '## 독립 실행에서 측정한 시스템 비용','',
           '각 분할 8편, 50% 컷, 방법별 1회 예열 뒤 3회. 입력 프롬프트와 가중치는 GPU에 준비하고 RGB 파일 읽기부터 매 프레임 CPU 라벨 출력까지 측정했다. 첫 출력은 컷 직후 RGB 준비부터 상태 준비와 첫 CPU 마스크까지다. 영상별 반복 중앙값을 이용하며 지연 P95는 8개 중앙값의 95백분위다. FPS는 프레임 수 합을 시간 합으로 나눴다. 피크는 전체 경로의 PyTorch 활성 할당량 중앙값으로 두 모델과 변환기가 상주한다. GPU 로딩·네트워크·채점은 제외했다.','',
           '| 분할 | 방법 | 첫 출력 중앙값 / P95 (ms) | 전체 FPS | 활성 피크 (MiB) |','|---|---|---:|---:|---:|']
    for ds in DATASETS:
        for m,c in cost_summary[ds].items():
            lines.append(f"| {ds} | {KO[m]} | {c['first_median']:.2f} / {c['first_p95']:.2f} | {c['fps']:.2f} | {c['peak_mib']:.1f} |")
    lines+=['','## 감사와 적용 범위','',
        f"MOSEv2 학습·개발 {source['mose_train_dev']:,}편과 보류 183편의 영상 ID 교집합은 0개였다. 첫·중간·끝 RGB 파일 해시가 중복된 보류 영상은 {len(source['sampled_rgb_overlaps'])}편이다. PUMaVOS에서 서로 다른 시퀀스에 똑같은 RGB 파일이 나타난 고유 해시는 {source['puma_shared_exact_rgb']}개로, 해당 연결을 묶으면 {len(source['puma_groups'])}개 그룹이다. 다른 인코딩이나 동일 촬영 장면, 기반 모델의 사전학습 노출까지 배제하는 감사 방식은 아니다. [중복 감사](source_audit.json)",'',
        'VOST에서는 중간 컷 이후 처음 등장한 객체 하나를 해당 컷에서 제외했다. VOST 255는 void로 처리했다. 여러 비교의 구간은 개별 탐색적 95% 구간이다. 단방향 Small→Base FIFO 조건이며 압축 장기 메모리, 역방향·반복 전환, 자동 전환 정책의 결과는 별도 검증이 필요하다. [영상별 품질](per_case.csv) · [영상별 비용](cost_per_video.csv) · [전체 집계](summary.json)']
    section=['## 학습·개발 영상과 RGB가 겹치는 시퀀스를 제외한 민감도 분석','',
        '모든 보류·외부 RGB 파일을 주소·값 및 sensory 학습·개발 목록의 모든 영상 프레임과 비교했다. 크기가 같은 파일의 SHA-256 전체를 대조했다. 기준은 압축 파일 바이트 일치이며, 같은 영상의 다른 인코딩이나 같은 촬영 장면까지 탐지하지 않는다. 성능을 열람해 제외한 영상은 없다.','',
        '| 분할 | RGB 중복 검출 / 전체 영상 | 제외 후 영상 / 파일 공유 그룹 | 학습형 전체 J&F | 0 초기화 대비 [95% 구간] | Small 대비 [95% 구간] |','|---|---:|---:|---:|---:|---:|']
    for ds,s in sensitivity.items():
        z=s['clean_paired']
        score_text=f"{s['clean_means']['learned']['suffix']:.2f}" if z else '—'
        section.append(f"| {ds} | {s['excluded']}/{aggregate[ds]['n']} | {s['remaining']} / {s['exact_rgb_cluster_count']} | {score_text} | {pretty(z['zero']) if z else '—'} | {pretty(z['small']) if z else '—'} |")
    section+=['','학습·개발 영상에 속한 RGB는 교사 수집 종료 시점 이후 프레임도 보수적으로 포함했다. 표는 영상을 균등 집계했다. 시험 영상끼리 같은 RGB 파일을 공유하는 연결 그룹에 같은 가중치를 준 민감도는 집계 JSON에 함께 기록했다. [프레임 전체 대조 기록](all_frame_audit.json)','']
    lines[lines.index('## 감사와 적용 범위'):lines.index('## 감사와 적용 범위')]=section
    prompt=read(OUT/'prompt_audit.json')
    assert not prompt['missing'] and sum(x['objects'] for x in prompt['counts'].values())==561
    native_geometry=[r for r in plan['cases'] if r['dataset']=='PUMaVOS'
                     and 'PUMaVOS/'+r['video'] not in prompt['geometry']]
    paired=[outcomes['PUMaVOS',r['video'],'50'] for r in native_geometry]
    same_size={m:fmean(row[m]['suffix'] for row in paired) for m in ('learned','small','zero')}
    lines+=['','PUMaVOS 5개 시퀀스에서 제공 RGB와 주석의 해상도가 달랐다. 모든 방법의 초기 프롬프트는 RGB 격자로, 채점용 예측은 주석 격자로 최근접 보간했다. '
            f"두 격자의 크기가 동일한 {len(paired)}편만 보아도 학습형 {same_size['learned']:.2f}, Small {same_size['small']:.2f}, 0 초기화 {same_size['zero']:.2f}였다. "
            '세 데이터셋의 전체 최초 객체 프롬프트 561개를 Cutie 내부 해상도로 축소한 후에도 모든 대상 ID가 보존됐다. [프롬프트 감사](prompt_audit.json)']
    (OUT/'결과.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    main()
