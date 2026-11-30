"""Verify that the proposed first-frame target set covers every indexed annotation."""
import json
from collections import Counter
from pathlib import Path

from PIL import Image

root = Path(__file__).resolve().parent
cohorts = json.loads((root / "candidates.json").read_text())
audit = {}
for dataset, cohort in cohorts.items():
    entries = []
    for row in cohort["cases"]:
        frames = sorted(Path(row["ann"]).glob("*.png"), key=lambda p:int(p.stem))
        assert len(frames) == row["n"]
        expected = set(row["ids"])
        extra = set()
        visible = Counter()
        for frame in frames:
            with Image.open(frame) as img:
                assert img.mode in ("P","L")
                present = {i for i,n in enumerate(img.histogram()) if n and i not in (0,255)}
            extra.update(present - expected)
            visible.update(present)
        entries.append(dict(video=row["video"], frames=len(frames), ids=row["ids"],
                            extra_ids=sorted(extra), visible_frames=dict(visible)))
    audit[dataset] = entries
print(json.dumps(audit,indent=2))
