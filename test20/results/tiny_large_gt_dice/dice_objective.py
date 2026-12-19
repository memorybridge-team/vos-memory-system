from functools import lru_cache
from pathlib import Path
import random
import torch
import torch.nn.functional as F
from jf_eval import video_paths
from frozen_reader import Teacher
from sam2.utils.misc import _load_img_as_tensor
from vos_memory_inspector.state_training.data import load_pair
from vos_memory_inspector.vos_metrics import read_indexed_png

class DiceObjective:
    def __init__(self, index, device, seed):
        self.reader = Teacher(device)
        self.device = device
        self.rng = random.Random(seed)
        self.parts = {}
        for role in ('train', 'validation'):
            samples = []
            for entry in index.role(role):
                c = entry['case']
                rgb, annotations = paths(c['dataset'], c['video_id'])
                switch = entry['runtime_switch_frame']
                assert int(rgb[switch].stem) == entry['alignment']['switch_frame_id']
                if switch + 1 >= len(rgb):
                    continue
                frame = rgb[switch+1]
                label = annotations / (frame.stem + '.png')
                if label.is_file() and int(frame.stem) <= c['future_end_frame']:
                    samples.append((entry,frame,label,len(rgb)))
            if not samples:
                raise ValueError('No annotated next frames in '+role)
            self.parts[role] = samples
            print('Dice eligible',role,len(samples),'of',len(index.role(role)),flush=True)

    def loss(self, model, item):
        entry, frame, label, count = item
        state = load_pair(entry)[0]['source_canonical']
        ids = state.validity[0,0]
        x = state.spatial_memory[:,:,ids].to(self.device).float()
        p = state.object_pointer[:,:,ids].to(self.device).float()
        spatial,pointer = model.translate_tensors(x,p)
        img,h,w = _load_img_as_tensor(str(frame),1024)
        img = img.float().sub(torch.tensor([.485,.456,.406])[:,None,None]).div(torch.tensor([.229,.224,.225])[:,None,None])
        meta = dict(frames=state.frame_indices[0,0,ids].tolist(),cond=state.is_conditioning[0,0,ids].tolist(),switch=entry['runtime_switch_frame'],offset=1,count=count)
        _,out=self.reader.read(self.reader.image(img),meta,spatial[0,0].bfloat16(),pointer[0,0])
        gt=read_indexed_png(label)
        assert gt.shape==(h,w)
        gt=torch.from_numpy(gt).to(self.device)
        valid=gt!=255
        truth=(gt==int(entry['case']['object_id'])).float()
        pred=F.interpolate(out[3].float(),(h,w),mode='bilinear',align_corners=False)[0,0].sigmoid()*valid
        return 1-(2*(pred*truth).sum()+1)/(pred.sum()+truth.sum()+1)

    def training_loss(self,model):
        return self.loss(model,self.rng.choice(self.parts['train']))

    @torch.no_grad()
    def validation_loss(self,model):
        return sum(self.loss(model,s).item() for s in self.parts['validation'])/len(self.parts['validation'])

paths=lru_cache(maxsize=None)(video_paths)
