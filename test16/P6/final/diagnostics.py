"""Offline comparison of translated and identity-copy banks to an independently computed Base prefix."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from evaluate_fifo import CHECKPOINT, MODEL_DIR
from pipeline import HERE, load_rows
from run import InferenceCore, extract_state, inject_state, mask, metrics, rgb, save, score_frame, timed, traced_step
from train import nets, setup
from translator import MemoryTranslator


def group(bank, idx):
    fields = dict(key=bank.k[idx], log_shrinkage=bank.s[idx].log())
    for obj in bank.buckets[idx]:
        fields[f"value.{obj}"] = bank.v[obj]
    return fields


def overlay(path, label):
    image = np.asarray(Image.open(path).convert("RGB")).copy()
    palette = np.array([[241, 73, 56], [41, 180, 242], [246, 196, 58], [117, 222, 125]])
    for obj in np.unique(label):
        if obj not in (0, 255):
            fg = label == obj
            image[fg] = .55 * image[fg] + .45 * palette[(int(obj)-1) % len(palette)]
    return Image.fromarray(image)


@torch.inference_mode()
def main():
    setup()
    path = MODEL_DIR / "best.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == CHECKPOINT
    checkpoint = torch.load(path, weights_only=True, map_location="cuda")
    model = MemoryTranslator().cuda().eval()
    model.load_state_dict(checkpoint["model"])
    (small,scfg),(base,bcfg) = nets()
    directory = HERE / "diagnostics"
    directory.mkdir(exist_ok=True)
    for row in load_rows("davis"):
        paths = sorted(Path(row["rgb"]).glob("*.jpg"), key=lambda p: int(p.stem))
        ann, ids = Path(row["ann"]), row["ids"]
        a = mask(ann / (paths[0].stem + ".png"), False)
        a[a == 255] = 0
        prompt = torch.from_numpy(a.astype(np.int64)).cuda()
        source, reference = InferenceCore(small,scfg), InferenceCore(base,bcfg)
        cut = 5
        prefix = {"small": [], "base": []}
        for t,p in enumerate(paths[:cut+1]):
            frame = rgb(p)
            for name, core in (("small",source),("base",reference)):
                prob = core.step(frame,prompt if t == 0 else None,ids if t == 0 else None)
                if t > 0:
                    label = core.output_prob_to_mask(prob).cpu().numpy().astype(np.int32)
                    prefix[name].append(score_frame(t,p,ann,ids,label,False))
        samples = []
        for i in range(4):
            snap, extract = timed(lambda: extract_state(source, mask_ids=ids,cursor=cut))
            tr, inject = timed(lambda: inject_state(snap,base,bcfg))
            _, translate = timed(lambda: model.translate_bank(tr.memory.work_mem))
            if i:
                samples.append(dict(extract=extract,inject=inject,translate=translate))
        direct = inject_state(snap,base,bcfg)
        bank = reference.memory.work_mem
        stats = {"direct":{}, "translator":{}}
        for idx in bank.buckets:
            targets = group(bank,idx)
            for method, core in (("direct",direct),("translator",tr)):
                for field, value in group(core.memory.work_mem,idx).items():
                    stats[method][f"{idx}/{field}"] = metrics(value,targets[field])
        frame = rgb(paths[cut+1])
        captured = {method:traced_step(core,frame) for method,core in
                    (("base",reference),("direct",direct),("translator",tr))}
        for m in stats:
            stats[m]["readout"] = metrics(captured[m]["readout"],captured["base"]["readout"])
        save(directory / (row["video"] + ".json"),
             dict(checkpoint=CHECKPOINT,video=row["video"],cut=cut,stages=samples,
                  snapshot_bytes=len(snap.data), offline=stats, prefix=prefix))
        if row["video"] in ("pigs","drift-chicane"):
            images = HERE / "examples"
            images.mkdir(exist_ok=True)
            for t in range(cut+1, min(len(paths),cut+12)):
                if t == cut+1:
                    pred = {m:c["mask"] for m,c in captured.items()}
                else:
                    frame = rgb(paths[t])
                    pred = {m:c.output_prob_to_mask(c.step(frame)) for m,c in
                            (("base",reference),("direct",direct),("translator",tr))}
                if t in (cut+1,cut+11):
                    labels = dict(gt=mask(ann / (paths[t].stem+".png"),False),
                                  **{m:y.cpu().numpy() for m,y in pred.items()})
                    for m, y in labels.items():
                        overlay(paths[t],y).save(images/f"{row['video']}-t{t}-{m}.png")
        del direct,tr,reference,source,captured
    print("DAVIS diagnostics complete",flush=True)


if __name__ == "__main__":
    main()
