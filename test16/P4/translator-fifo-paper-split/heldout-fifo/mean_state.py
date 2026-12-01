"""Training-video-equal Base mean, using the same frozen pairs as the fitted ridge."""
import json
import torch
from prepare import OUT
import sys
sys.path.insert(0,str(OUT.parent/'sensory-1x1'))
from collect_sensory import training_rows,fingerprint
from build_manifest import digest,write_json

def main():
    parent=OUT.parent/'sensory-1x1'
    assert digest(parent/'sensory.pt')=='5e9a0738fbd21749c4c60d7fc3e595886bd7a1def56af57693c78129bd6d5efb'
    version=fingerprint()
    acc=torch.zeros(256,dtype=torch.double)
    rows=training_rows()
    for r in rows:
        s=torch.load(parent/'pairs'/r['dataset']/(r['video']+'.pt'),weights_only=True,mmap=True)
        assert s['signature']==(version,r['dataset'],r['video'])
        acc+=s['y'].mean(0,dtype=torch.double)
    write_json(OUT/'mean.json',dict(n=len(rows),mean=(acc/len(rows)).tolist(),source=version))

if __name__=='__main__':
    main()
