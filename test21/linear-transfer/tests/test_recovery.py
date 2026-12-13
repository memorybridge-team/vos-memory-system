import fcntl
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

from linear_transfer import adamw, campaign, evaluation
from linear_transfer.common import read_json, write_json
from linear_transfer.data import catalog
from linear_transfer.mapper import load
from linear_transfer.pipeline import fit, select
from test_pipeline import fixture


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.cfg = fixture(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def prepared(self):
        run = self.root / 'run'
        fit(self.cfg, run, smoke_videos=2)
        selected = run / 'selection'
        select(run, selected)
        return run, selected

    def test_record_resume_preserves_seeded_windows(self):
        data = adamw.RecordData(catalog(self.cfg), self.cfg)
        expected = list(data.batches('train', 2, epoch=5))
        actual = list(data.batches('train', 2, epoch=5, skip_records=2))
        self.assertEqual(len(actual), 1)
        for a, b in zip(actual[0], expected[1]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_adamw_recovers_mid_epoch_optimizer_and_scheduler_exactly(self):
        run, _ = self.prepared()
        cmp = adamw.recipe_module(self.cfg)
        recipe = dict(cmp.recipe(), global_records=2, micro_records=1)
        reference, resumed = self.root / 'reference', self.root / 'resumed'
        with patch.object(cmp, 'recipe', return_value=recipe):
            expected = adamw.train(run, reference, epochs=2)
            original, calls = cmp.optimize_window, 0
            def interrupted(*args, **kwargs):
                nonlocal calls
                calls += 1
                value = original(*args, **kwargs)
                if calls == 2:
                    raise KeyboardInterrupt('interrupt after an uncommitted optimizer update')
                return value
            with patch.object(cmp, 'optimize_window', side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    adamw.train(run, resumed, epochs=2)
            checkpoint = torch.load(resumed / 'resume.pt', weights_only=True)
            self.assertEqual(checkpoint['epoch_index'], 0)
            self.assertEqual(checkpoint['seen'], 2)
            actual = adamw.train(run, resumed, epochs=2, resume=True)
            self.assertEqual(actual['history'], expected['history'])
            self.assertEqual(actual['optimizer_steps'], 4)
            a, _ = load(reference / 'affine.pt')
            b, _ = load(resumed / 'affine.pt')
            for name, tensor in a.state_dict().items():
                torch.testing.assert_close(tensor, b.state_dict()[name], rtol=0, atol=0)
            with patch.object(cmp, 'optimize_window', side_effect=AssertionError('must not retrain')):
                adamw.train(run, resumed, epochs=2, resume=True)
            with self.assertRaisesRegex(ValueError, 'unchanged'):
                adamw.train(run, resumed, epochs=1, resume=True)

    def test_evaluation_resume_does_not_double_count(self):
        _, selected = self.prepared()
        reference = evaluation.evaluate(selected, output=self.root / 'reference')
        out, original, calls = self.root / 'resumed', evaluation.load_pair, 0
        def interrupted(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise KeyboardInterrupt('interrupt between pairs')
            return original(*args)
        with patch.object(evaluation, 'load_pair', side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                evaluation.evaluate(selected, output=out)
        with patch.object(evaluation, 'load_pair', wraps=original) as reader:
            actual = evaluation.evaluate(selected, output=out, resume=True)
            self.assertEqual(reader.call_count, 2)
        self.assertEqual(actual['metrics'], reference['metrics'])
        with patch.object(evaluation, 'load_pair', side_effect=AssertionError('must not reread pairs')):
            evaluation.evaluate(selected, output=out, resume=True)
        with self.assertRaisesRegex(ValueError, 'unchanged'):
            evaluation.evaluate(selected, split='development', output=out, resume=True)
        with (out / 'metrics.csv').open('a') as stream:
            stream.write('modified')
        with self.assertRaisesRegex(ValueError, 'CSV changed'):
            evaluation.evaluate(selected, output=out, resume=True)

    def test_completed_fit_rejects_different_runtime(self):
        from linear_transfer.pipeline import load_run
        run, _ = self.prepared()
        with patch('linear_transfer.pipeline.environment', return_value={'device': 'different'}):
            with self.assertRaisesRegex(ValueError, 'runtime differs'):
                load_run(run)

    def test_full_campaign_only_fits_closed_form_and_evaluates(self):
        stages = campaign.build_stages(self.root)
        self.assertEqual(len(stages), 4)
        self.assertEqual([s['name'] for s in stages], [
            'lvos.fit', 'lvos.closed_form_evaluation', 'mose.fit', 'mose.closed_form_evaluation'])
        for stage in stages:
            self.assertNotIn('--smoke-videos', stage['argv'])
            self.assertNotIn('--epochs', stage['argv'])
            self.assertNotIn('train-adamw', stage['argv'])
            self.assertNotIn('--adamw-dir', stage['argv'])
            self.assertIn('--resume', stage['argv'])

    def test_campaign_lock_rejects_second_worker_before_start(self):
        runs = self.root / 'runs'
        runs.mkdir()
        with (runs / '.campaign.lock').open('w') as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch.object(campaign, 'ROOT', self.root):
                with self.assertRaisesRegex(ValueError, 'another campaign'):
                    campaign.run(runs / 'run', self.root / 'unused-preflight.json')

    def test_stale_preflight_stops_before_creating_run(self):
        ready = self.root / 'preflight.json'
        write_json(ready, {'status': 'ready', 'inputs': {'revision': 'old'}})
        out = self.root / 'runs' / 'run'
        with patch.object(campaign, 'ROOT', self.root), patch.object(campaign, 'current_inputs', return_value={'revision': 'new'}):
            with self.assertRaisesRegex(ValueError, 'stale'):
                campaign.run(out, ready)
        self.assertFalse(out.exists())

    def test_failed_stage_stops_campaign_without_starting_next(self):
        ready = self.root / 'preflight.json'
        write_json(ready, {'status': 'ready', 'inputs': {}})
        out = self.root / 'runs' / 'run'
        stages = [dict(name=name, kind='evaluate', dataset='lvos', output=str(out / name), argv=argv)
            for name, argv in [('first', [sys.executable, '-c', 'raise SystemExit(4)']),
                               ('second', [sys.executable, '-c', 'raise SystemExit(0)'])]]
        real_sleep = time.sleep
        with patch.object(campaign, 'ROOT', self.root), patch.object(campaign, 'current_inputs', return_value={}), \
             patch.object(campaign, 'build_stages', return_value=stages), \
             patch.object(campaign.time, 'sleep', side_effect=lambda _: real_sleep(.01)):
            with self.assertRaisesRegex(ValueError, 'first failed'):
                campaign.run(out, ready)
        state = read_json(out / 'state.json')
        self.assertEqual(state['status'], 'incomplete')
        self.assertEqual(state['stages']['second']['status'], 'pending')
        self.assertEqual(state['stages']['second']['attempts'], [])
        self.assertEqual(state['stages']['first']['attempts'][0]['exit_code'], 4)


if __name__ == '__main__':
    unittest.main()
