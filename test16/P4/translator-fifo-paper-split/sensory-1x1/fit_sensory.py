"""Fit a standardized affine ridge regression with equal total weight per video."""
from collections import Counter, defaultdict
import hashlib
import json

import torch

from collect_sensory import OUT, fingerprint, training_rows
from build_manifest import digest, write_json
from sensory_model import SensoryTranslator

RIDGE = 0.001


def main():
    torch.set_num_threads(4)
    rows = training_rows()
    assert Counter(r["dataset"] for r in rows) == {"MOSEv2":2963,"LVOSv2":420}
    paths = [OUT/"pairs"/r["dataset"]/(r["video"]+".pt") for r in rows]
    assert set(paths) == set((OUT/"pairs").glob("*/*.pt"))
    version = fingerprint()
    signature = hashlib.sha256((version+digest(OUT/"fit_sensory.py")+digest(OUT/"sensory_model.py")).encode()).hexdigest()
    model_file, audit_file = OUT/"sensory.pt", OUT/"training.json"
    if model_file.exists() and audit_file.exists():
        old = json.loads(audit_file.read_text())
        assert old["signature"]==signature and old["checkpoint_sha256"]==digest(model_file)
        return
    xx = torch.zeros((256,256),dtype=torch.float64)
    xy = torch.zeros_like(xx)
    mx, my, yy = [torch.zeros(256,dtype=torch.float64) for _ in range(3)]
    audit = defaultdict(Counter)
    for row,path in zip(rows,paths):
        saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        assert saved["signature"] == (version,row["dataset"],row["video"])
        x,y = saved["x"].double(),saved["y"].double()
        position = saved["position"]
        assert x.shape==y.shape==(len(position),256) and len(x)>0
        starts = {obj:int(t) for t, ids in row["prompts"].items() for obj in ids}
        expected = {(t, obj) for obj, start in starts.items() for t in
                    ((start+row["stops"][str(obj)]+1)//2, row["stops"][str(obj)])}
        assert {tuple(loc) for loc in position[:,:2].unique(dim=0).tolist()} == expected
        assert len(position.unique(dim=0))==len(x)
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        mx += x.mean(0)
        my += y.mean(0)
        yy += y.square().mean(0)
        xx.addmm_(x.T,x,alpha=1/len(x))
        xy.addmm_(x.T,y,alpha=1/len(x))
        audit[row["dataset"]].update(videos=1, sites=len(x), object_times=len(expected))
    mx,my,xx,xy,yy = (item/len(rows) for item in (mx,my,xx,xy,yy))
    cov = xx - torch.outer(mx,mx)
    cross = xy - torch.outer(mx,my)
    scale = cov.diag().clamp_min(1e-12).sqrt()
    standardized = cov/scale[:,None]/scale[None,:]
    standardized.diagonal().add_(RIDGE)
    rhs = cross/scale[:,None]
    beta = torch.linalg.solve(standardized,rhs)
    assert (standardized@beta-rhs).abs().max() < 1e-8
    w = beta/scale[:,None]
    bias = my-mx@w
    var = yy-my.square()
    residual = var-2*(w*cross).sum(0)+(w*(cov@w)).sum(0)
    assert torch.isfinite(residual).all() and residual.min()>=-1e-9
    model = SensoryTranslator()
    with torch.no_grad():
        model.weight.copy_(w.T[:,:,None,None])
        model.bias.copy_(bias)
        example = x[:8].float()
        applied = model(example[:,:,None,None])[:,:,0,0]
        expected = ((example.double()-mx)/scale)@beta+my
        assert torch.allclose(applied.double(),expected,atol=2e-5,rtol=2e-5)
    temp = model_file.with_suffix(".tmp")
    torch.save(dict(signature=signature, model=model.state_dict()),temp)
    temp.replace(model_file)
    write_json(audit_file,dict(signature=signature,checkpoint_sha256=digest(model_file),
                              parameters=sum(p.numel() for p in model.parameters()), ridge=RIDGE,
                              partitions=dict(audit), train_video_weighted_r2=float(1-residual.sum()/var.sum())))
    print(audit_file.read_text(),flush=True)


if __name__=="__main__":
    main()
