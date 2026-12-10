"""Copy the six-direction trainer and evaluator into test19 and patch them at fixed anchors.

Run once on gpu-server from ~/vos-memory-system/test19. Refuses to overwrite an existing copy.
"""
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
RUN = Path.home() / 'cmmt-six-direction-training'
EVAL = RUN / 'six-direction-jf-full.vzL8SW'
DICE = RUN / 'tiny-large-gt-dice.uWaOfZ'


def patch(path, edits):
    text = path.read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f'{path.name}: anchor found {text.count(old)} times: {old!r}')
        text = text.replace(old, new)
    path.write_text(text)


if (HERE / 'source').exists():
    raise SystemExit('source/ already exists; test19 setup ran before')
shutil.copytree(RUN / 'source', HERE / 'source', ignore=shutil.ignore_patterns('__pycache__'))
for name in ('jf_eval.py', 'unseen_eval.py', 'cohorts.json', 'paper-puma.gpu0.names', 'paper-puma.gpu1.names',
             'full-m3.gpu0.names', 'full-m3.gpu1.names'):
    shutil.copy2(EVAL / name, HERE / name)
shutil.copy2(DICE / 'frozen_reader.py', HERE / 'frozen_reader.py')
(HERE / 'data').mkdir()
shutil.copy2(EVAL / 'data/normalization.json', HERE / 'data/normalization.json')  # read by jf_eval at import

I = ' ' * 4
patch(HERE / 'source/src/vos_memory_inspector/state_training/trainer.py', [
    (f'{I}signature = digest(identity)\n',
     f'{I}from test19_objective import Test19\n'
     f'{I}test19 = Test19(index, device, config.seed, world, name, model)\n'
     f"{I}identity['test19'] = test19.identity()\n"
     f'{I}signature = digest(identity)\n'),
    (f'{I*2}for epoch in range(start, config.max_epochs):\n',
     f'{I*2}for epoch in range(start, config.max_epochs):\n'
     f'{I*3}epoch_steps = 0\n'),
    (f'{I*4}optimizer.zero_grad(set_to_none=True)\n',
     f'{I*4}pointer_denominator, spatial_denominator = test19.denominators(batches, pointer_denominator, spatial_denominator)\n'
     f'{I*4}optimizer.zero_grad(set_to_none=True)\n'),
    (f"{I*7}pe = (p - batch['target_pointer'].float()).square().mean(1)\n",
     f"{I*7}pe = (p - batch['target_pointer'].float()).square().mean(1)\n"
     f'{I*7}se, pe = test19.weigh(se, pe, batch)\n'),
    (f'{I*4}torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm, error_if_nonfinite=True)\n',
     f'{I*4}test19.extra_step(model, step)\n'
     f'{I*4}torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm, error_if_nonfinite=True)\n'),
    (f'{I*4}step += 1\n',
     f'{I*4}step += 1\n'
     f'{I*4}epoch_steps += 1\n'
     f'{I*4}if test19.stop(epoch_steps):\n'
     f'{I*5}break\n'),
    (f'{I*3}if next(loader, None) is not None:\n',
     f'{I*3}if not test19.smoke_steps and next(loader, None) is not None:\n'),
    (f"{I*3}val_loss = validation['all']['state_loss']\n",
     f"{I*3}val_loss = test19.selection_loss(model, validation)\n"),
])

# Evaluator: arm_<key> loads runs/<key>/train/paired_translators.pt under REVIEW_ROOT (this folder).
patch(HERE / 'jf_eval.py', [
    (f"{I*2}if name == 'target':\n",
     f"{I*2}if name.startswith('arm_'):\n"
     f'{I*3}if name not in self.runs:\n'
     f'{I*4}from vos_memory_inspector.translator_artifact import load_learned_translator\n'
     f"{I*4}path = ROOT / 'runs' / name[4:] / 'train/paired_translators.pt'\n"
     f"{I*4}self.runs[name] = load_learned_translator(path, 'transformer').to(self.device).float().eval()\n"
     f'{I*3}a, b = self.runs[name].translate_tensors(x[None, None], p[None, None])\n'
     f'{I*3}return a[0, 0], b[0, 0]\n'
     f"{I*2}if name == 'target':\n"),
])
print('test19 setup done')
