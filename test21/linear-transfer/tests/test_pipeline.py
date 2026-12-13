import copy
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from linear_transfer.common import ROOT, write_json, sha
from linear_transfer.data import load_config, external, catalog, load_pair, chunks
from linear_transfer.mapper import StateMapper
from linear_transfer.pipeline import fit, select, load_run
from linear_transfer.evaluation import evaluate
from linear_transfer.adamw import train, load_comparable


def fixture(root):
    cfg=load_config(ROOT/'configs/mose.json')
    cfg.update(data_root=str(root/'cache'),download_manifest=str(root/'download.json'),
               checkpoint_pairs=1,threads=2)
    schema,pairs=external(cfg)
    objects=[]
    for i,(split,video) in enumerate([('fit','train_a'),('fit','train_b'),('development','dev_a')]):
        torch.manual_seed(i+7)
        frames=torch.tensor([[[0,1,2]]])
        valid=torch.tensor([[[True,True,False]]])
        state=schema.CanonicalState(spatial_memory=torch.randn(1,1,3,64,64,64).bfloat16(),
            object_pointer=torch.randn(1,1,3,256),presence_logits=torch.zeros(1,1,3,1),
            frame_indices=frames,slot_order=frames.clone(),is_conditioning=frames==0,
            validity=valid,object_ids=(1,),switch_frame=2,metadata={'test_note':'preserve'})
        target=copy.deepcopy(state)
        target.spatial_memory=(state.spatial_memory.float()*.8+.1).bfloat16()
        target.object_pointer=state.object_pointer*.7+.2
        # Invalid entries must not contribute to either regression.
        target.spatial_memory[~valid]=100
        target.object_pointer[~valid]=100
        meta=dict(pairs.MODELS,video_id=video,object_id=1,switch_frame=2,num_frames=20,
            cache_mode='state_only',active_memory_only=True,num_maskmem=7,max_obj_ptrs_in_encoder=16,
            upstream_commit='fixture')
        p=Path(cfg['data_root'])/split/f'{video}.pt'
        pairs.save_pair(p,state,target,meta)
        for f in [p,p.with_suffix('.prepare.json'),p.with_suffix('.pt.sha256')]:
            objects.append(dict(Key='CMMT-task07-artifacts/production/mose/cache/'+f.relative_to(cfg['data_root']).as_posix(),Size=f.stat().st_size))
    write_json(cfg['download_manifest'],dict(objects=objects))
    return cfg


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.cfg=fixture(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_catalog_and_validity_observation_counts(self):
        c=catalog(self.cfg)
        self.assertEqual(c['counts']['fit']['records'],4)
        s,t,_=load_pair(c['rows'][0],self.cfg)
        counts={'pointer':0,'spatial':0}
        for h,x,y in chunks(s,t,777):
            counts[h]+=len(x)
            self.assertLess(float(y.max()),100)
        self.assertEqual(counts,dict(pointer=2,spatial=8192))

    def test_lvos_preserves_original_index_order_for_adamw(self):
        original=catalog(self.cfg)
        manifest=json.loads(Path(self.cfg['download_manifest']).read_text())
        for item in manifest['objects']:item['Key']=item['Key'].replace('/mose/','/lvos/')
        write_json(self.cfg['download_manifest'],manifest)
        entries=[]
        for row in reversed(original['rows']):
            entries.append(dict(path=row['path'],sha256=row['sha256'],records=2,
                valid_indices=[[0,0,0],[0,0,1]],runtime_switch_frame=row['switch_frame'],
                case=dict(paired_split=row['split'],video_id=row['video_id'],object_id=row['object_id'])))
        index=self.root/'index.json'
        write_json(index,dict(state='tensor_validated',schema_version='cmmt.lvos_operational_cache_index.v1',
            identity=dict(scope='full_frozen_fit_development'),entries=entries,
            normalization=dict(scope='fit_only',scales=dict(spatial=1.,pointer=1.))))
        cfg=dict(self.cfg,dataset='lvos',index=str(index),index_sha256=sha(index))
        rows=catalog(cfg)['rows']
        self.assertEqual([r['path'] for r in rows],[e['path'] for e in entries])

    def test_checksum_corruption_rejected(self):
        c=catalog(self.cfg);row=c['rows'][0];p=Path(row['path'])
        raw=bytearray(p.read_bytes());raw[-20]^=1;p.write_bytes(raw)
        with self.assertRaisesRegex(ValueError,'changed'):
            load_pair(row,self.cfg)

    def test_incomplete_download_not_silently_skipped(self):
        c=catalog(self.cfg)
        Path(c['rows'][0]['path']).unlink()
        with self.assertRaisesRegex(ValueError,'incomplete'):
            catalog(self.cfg)

    def test_video_leakage_rejected(self):
        p=Path(self.cfg['data_root'])/'development/dev_a.prepare.json'
        value=json.loads(p.read_text());value['video_id']='train_a';write_json(p,value)
        manifest=json.loads(Path(self.cfg['download_manifest']).read_text())
        for item in manifest['objects']:
            if item['Key'].endswith('development/dev_a.prepare.json'):item['Size']=p.stat().st_size
        write_json(self.cfg['download_manifest'],manifest)
        with self.assertRaisesRegex(ValueError,'video-disjoint'):
            catalog(self.cfg)

    def test_mapper_preserves_metadata_and_padding(self):
        c=catalog(self.cfg);s,_,_=load_pair(c['rows'][0],self.cfg)
        model=StateMapper()
        with torch.no_grad():model.feature.bias.fill_(1)
        out=model.translate(s)
        torch.testing.assert_close(out.spatial_memory[~s.validity],s.spatial_memory[~s.validity])
        for name in ['frame_indices','slot_order','validity','is_conditioning','presence_logits']:
            torch.testing.assert_close(getattr(out,name),getattr(s,name))
        self.assertEqual(out.metadata['test_note'],'preserve')
        self.assertEqual(out.positional_information['policy'],'regenerate_at_target')
        self.assertNotIn('translation',s.metadata)

    def test_end_to_end_stats_select_precision_and_aw(self):
        run=self.root/'run'
        fit(self.cfg,run,smoke_videos=1)
        _,collection,stats=load_run(run)
        self.assertEqual(stats['fit']['spatial'].n,collection['counts']['fit']['records']*4096)
        sel=self.root/'selection';select(run,sel)
        result=evaluate(sel,output=self.root/'eval')
        self.assertEqual(result['status'],'complete')
        m=result['metrics']['development']
        self.assertLess(m['ridge']['spatial']['fp32']['mse'],m['direct']['spatial']['fp32']['mse'])
        self.assertGreaterEqual(m['ridge']['spatial']['handoff']['precision_mse_vs_fp64'],0)
        aw=self.root/'adamw';train(run,aw,epochs=1)
        with_aw=evaluate(sel,adamw_dir=aw,output=self.root/'eval_aw')
        self.assertIn('adamw',with_aw['metrics']['development'])
        self.assertFalse(with_aw['adamw']['formal_recipe'])

    def test_select_reuses_statistics_without_reading_pairs(self):
        run=self.root/'run';fit(self.cfg,run)
        with patch('linear_transfer.data.load_pair',side_effect=AssertionError('must not open data')):
            select(run,self.root/'sweep',[0.,.05])
        self.assertTrue((self.root/'sweep/mapper/ridge.pt').exists())

    def test_resume_rejects_config_change(self):
        run=self.root/'run';fit(self.cfg,run)
        changed=dict(self.cfg,threads=1)
        with self.assertRaisesRegex(ValueError,'unchanged'):
            fit(changed,run,resume=True)

    def test_resume_completed_fit_does_not_double_count(self):
        run=self.root/'run';fit(self.cfg,run)
        fit(self.cfg,run,resume=True)
        _,_,stats=load_run(run)
        self.assertEqual(stats['fit']['pointer'].n,4)

    def test_interrupted_fit_resumes_committed_pair_boundary(self):
        import linear_transfer.pipeline as pipeline
        run=self.root/'run';original=pipeline.load_pair;calls=0
        def interrupt(row,cfg):
            nonlocal calls
            calls+=1
            if calls==2:raise KeyboardInterrupt('simulated interruption')
            return original(row,cfg)
        with patch.object(pipeline,'load_pair',side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):fit(self.cfg,run)
        self.assertEqual(json.loads((run/'fit_report.json').read_text())['status'],'incomplete')
        fit(self.cfg,run,resume=True)
        _,_,stats=load_run(run)
        self.assertEqual(stats['fit']['pointer'].n,4)

    def test_changed_statistics_rejected(self):
        run=self.root/'run';fit(self.cfg,run)
        with (run/'stats/fit.pt').open('ab') as f:f.write(b'changed')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):load_run(run)

    def test_other_training_recipe_rejected(self):
        path=self.root/'aw';path.mkdir()
        write_json(path/'train_report.json',dict(status='complete',comparison_protocol=None,config={}))
        with self.assertRaisesRegex(ValueError,'recipe mismatch'):
            load_comparable(path,dict(config=self.cfg),catalog(self.cfg))


if __name__=='__main__':unittest.main()
