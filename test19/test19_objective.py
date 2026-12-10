"""test19: train the conditioning (first-prompt) record harder, Small -> Large.

Arms, each continuing the six-direction Small->Large Transformer for 3 epochs:
  c0  state loss only (control for the extra training itself)
  a1  state loss with conditioning records weighted so they carry half of the total loss
  a2  state loss + read matching: frozen Large reads frame switch+1 with only the conditioning
      record, translated vs native; MSE of the memory-conditioned feature and the low-res mask logits

The trainer copy in source/ calls Test19 at fixed points (see setup.py).
"""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import random

import torch
import torch.distributed as dist
import torch.nn.functional as F

ARMS = ('c0', 'a1', 'a2')
PARENT = Path.home() / 'cmmt-six-direction-training/small-to-large/train/paired_translators.pt'
NORMALIZATION_SAMPLES = 64
TERMS = ('feature', 'mask', 'score')
LOGIT_CLAMP = 32.


def sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Test19:
    def __init__(self, index, device, seed, world, name, model):
        from vos_memory_inspector.state_training.trainer import restore_model
        self.arm = os.environ['TEST19_ARM']
        if self.arm not in ARMS:
            raise ValueError(f'unknown arm {self.arm}')
        self.device, self.world = torch.device(device), world
        # Smoke only: stop each epoch after this many optimizer steps and shorten read validation.
        self.smoke_steps = int(os.environ.get('TEST19_SMOKE_STEPS', 0))
        parent_sha = sha256(PARENT)
        if parent_sha != os.environ['TEST19_PARENT_SHA256']:
            raise ValueError('Small-to-Large parent changed')
        payload = torch.load(PARENT, map_location='cpu', weights_only=True)[name]
        model.load_state_dict(restore_model(name, payload).state_dict(), strict=True)
        train = index.role('train')
        records = sum(e['records'] for e in train)
        # The first prompt is the only conditioning record of a case; smoke.py checks this on samples.
        self.weight = (records - len(train)) / len(train) if self.arm == 'a1' else 1.0
        self.info = dict(arm=self.arm, parent_sha256=parent_sha, train_cases=len(train), train_records=records,
                         cond_weight=self.weight, smoke_steps=self.smoke_steps)
        self.read = None
        if self.arm == 'a2':
            if world != 1:
                raise ValueError('a2 runs on one process')
            model.to(self.device)
            self.read = ReadMatch(index, self.device, seed, model, self.smoke_steps)
            self.info['read_match'] = self.read.info
        print('test19', json.dumps(self.info), flush=True)

    def identity(self):
        return json.loads(json.dumps(self.info))

    def weights(self, batch):
        return 1 + (self.weight - 1) * batch['conditioning'].to(self.device).float()

    def weigh(self, se, pe, batch):
        if self.arm != 'a1':
            return se, pe
        w = self.weights(batch)
        return se * w, pe * w

    def denominators(self, batches, pointer_denominator, spatial_denominator):
        """a1: both loss terms are divided by the window's summed weights instead of its record count."""
        if self.arm != 'a1':
            return pointer_denominator, spatial_denominator
        total = torch.zeros((), device=self.device, dtype=torch.float64)
        for b in batches:
            total += self.weights(b).double().sum()
        if self.world > 1:
            dist.all_reduce(total)
        return float(total), total

    def extra_step(self, model, step):
        if self.read is None:
            return
        loss = self.read.training_loss(model)
        if not bool(torch.isfinite(loss)):
            raise ValueError('nonfinite read-matching loss')
        loss.backward()
        self.read.train_sum += float(loss.detach())
        self.read.train_steps += 1
        if step % 500 == 0 or self.smoke_steps:
            print('step', step, 'read-matching loss', float(loss), flush=True)

    def stop(self, step_in_epoch):
        return bool(self.smoke_steps) and step_in_epoch >= self.smoke_steps

    def selection_loss(self, model, validation):
        """Each arm selects its epoch by its own objective on the validation role."""
        state = validation['all']['state_loss']
        if self.device.type == 'cuda':
            validation['test19_peak_gpu_gib'] = torch.cuda.max_memory_allocated(self.device) / 2 ** 30
        if self.arm == 'c0':
            return state
        if self.arm == 'a1':
            c, r = validation['conditioning'], validation['nonconditioning']
            value = (self.weight * c['records'] * c['state_loss'] + r['records'] * r['state_loss']) / \
                (self.weight * c['records'] + r['records'])
            validation['test19_weighted_state_loss'] = value
            return value
        read = self.read.validation_loss(model)
        validation['test19_read_loss'] = read
        validation['test19_read_train_loss'] = self.read.train_sum / max(self.read.train_steps, 1)
        self.read.train_sum, self.read.train_steps = 0., 0
        validation['test19_combined_loss'] = state + read
        return state + read


class ReadMatch:
    """Large's read of frame switch+1 with only the conditioning record: translated vs native."""

    def __init__(self, index, device, seed, model, smoke):
        from jf_eval import video_paths
        from frozen_reader import Teacher
        paths = lru_cache(maxsize=None)(video_paths)
        self.reader = Teacher(device)
        self.device = device
        self.rng = random.Random(seed)
        self.parts = {}
        for role in ('train', 'validation'):
            samples = []
            for entry in index.role(role):
                c = entry['case']
                rgb, _ = paths(c['dataset'], c['video_id'])
                switch = entry['runtime_switch_frame']
                if int(rgb[switch].stem) != entry['alignment']['switch_frame_id']:
                    raise ValueError('switch frame does not match the RGB timeline')
                if switch + 1 < len(rgb):
                    samples.append((entry, rgb[switch + 1], len(rgb)))
            if not samples:
                raise ValueError('no next frame in ' + role)
            self.parts[role] = samples
        if smoke:
            self.parts['validation'] = random.Random(1).sample(self.parts['validation'], 16)
        self.train_sum, self.train_steps = 0., 0
        # Fixed before training: each term is divided by its mean under the parent model, so both start near 1.
        probe = random.Random(0).sample(self.parts['validation'], min(NORMALIZATION_SAMPLES, len(self.parts['validation'])))
        model.eval()
        with torch.no_grad():
            values = [self.terms(model, s) for s in probe]
        model.train()
        self.scale = {k: sum(float(v[i]) for v in values) / len(values) for i, k in enumerate(TERMS)}
        if not all(v > 0 for v in self.scale.values()):
            raise ValueError(f'degenerate read-matching scale {self.scale}')
        self.info = dict(train=len(self.parts['train']), validation=len(self.parts['validation']),
                         scale=self.scale, normalization_samples=len(probe), logit_clamp=LOGIT_CLAMP,
                         read='frame switch+1, conditioning record only, frozen Large; mean of three MSE terms '
                              '(memory-conditioned feature, low-res mask logits clamped, object score logit), '
                              'each divided by its parent-model mean')

    @staticmethod
    @lru_cache(maxsize=128)
    def _image(path):
        from sam2.utils.misc import _load_img_as_tensor
        img, _, _ = _load_img_as_tensor(str(path), 1024)
        mean = torch.tensor([.485, .456, .406])[:, None, None]
        std = torch.tensor([.229, .224, .225])[:, None, None]
        return img.float().sub(mean).div(std)

    def terms(self, model, item):
        from vos_memory_inspector.state_training.data import load_pair
        entry, frame, count = item
        pair = load_pair(entry)[0]
        source, target = pair['source_canonical'], pair['target_canonical']
        cs = source.validity[0, 0] & source.is_conditioning[0, 0]
        ct = target.validity[0, 0] & target.is_conditioning[0, 0]
        if int(cs.sum()) != 1 or not torch.equal(cs, ct):
            raise ValueError('expected one shared conditioning record')
        frames = source.frame_indices[0, 0, cs].tolist()
        x = source.spatial_memory[:, :, cs].to(self.device).float()
        p = source.object_pointer[:, :, cs].to(self.device).float()
        spatial, pointer = model.translate_tensors(x, p)
        view = self.reader.image(self._image(frame))
        meta = dict(frames=frames, cond=[True], switch=entry['runtime_switch_frame'], offset=1, count=count)
        with torch.no_grad():
            feat_t, out_t = self.reader.read(view, meta, target.spatial_memory[0, 0, ct].to(self.device).bfloat16(),
                                             target.object_pointer[0, 0, ct].to(self.device).float(), alone=True)
        feat_s, out_s = self.reader.read(view, meta, spatial[0, 0].bfloat16(), pointer[0, 0], alone=True)
        feature = F.mse_loss(feat_s, feat_t)
        # Large writes -1024 into every mask logit when it calls the object absent, so one presence flip
        # would dominate an unclamped MSE (smoke v1: scale 6.3e4, single-step spikes x17). Clamp the logits
        # and match the object score (out[6]) as its own term.
        mask = F.mse_loss(out_s[3].float().clamp(-LOGIT_CLAMP, LOGIT_CLAMP),
                          out_t[3].float().clamp(-LOGIT_CLAMP, LOGIT_CLAMP))
        score = F.mse_loss(out_s[6].float(), out_t[6].float())
        return feature, mask, score

    def loss(self, model, item):
        values = self.terms(model, item)
        return sum(v / self.scale[k] for k, v in zip(TERMS, values)) / len(TERMS)

    def training_loss(self, model):
        return self.loss(model, self.rng.choice(self.parts['train']))

    @torch.no_grad()
    def validation_loss(self, model):
        return sum(float(self.loss(model, s)) for s in self.parts['validation']) / len(self.parts['validation'])
