"""Load the paper dataset split. Standard library only; copy this folder to the server as is.

    from ieie_split import load_split
    split = load_split()
    split.videos("train", "MOSEv2")          # sorted video IDs
    split.root("validation", "LVOSv2")       # server data folder
    split.role("MOSEv2", "06ea172e")         # "train" | "validation" | "test" | None
    split.check(train_ids, role="train", dataset="MOSEv2")   # raises if any ID is outside that role
"""
import hashlib
import json
from pathlib import Path

SPLIT_PATH = Path(__file__).resolve().parent / "ieie_split.json"
# Update only when build_split.py is rerun on purpose.
SPLIT_SHA256 = "d8ef11f05b075ae937567ffd04cc303d2becf90db126b113ae12976a7be610eb"

ROLES = ("train", "validation", "test")


class Split:
    def __init__(self, data):
        self.data = data
        self._role = {(ds, vid): role
                      for role, by_ds in data["roles"].items()
                      for ds, vids in by_ds.items() for vid in vids}

    def datasets(self, role):
        return sorted(self.data["roles"][role])

    def videos(self, role, dataset):
        assert role in ROLES, role
        return list(self.data["roles"][role].get(dataset, []))

    def cases(self, role, dataset):
        """Per-video prompt/switch frames from the paper index (train/validation)
        or start/cut frames of the held-out protocol (test)."""
        return self.data["cases"][role].get(dataset, {})

    def root(self, role, dataset):
        return Path(self.data["data_roots"][dataset][role])

    def role(self, dataset, video):
        return self._role.get((dataset, video))

    def check(self, video_ids, role, dataset):
        allowed = set(self.data["roles"][role].get(dataset, []))
        bad = sorted(set(video_ids) - allowed)
        if bad:
            where = {v: self.role(dataset, v) for v in bad[:10]}
            raise ValueError(f"{len(bad)} {dataset} videos are not in '{role}': {where}")


def load_split(path=SPLIT_PATH, expected_sha256=SPLIT_SHA256):
    raw = Path(path).read_bytes()
    if expected_sha256 is not None:
        got = hashlib.sha256(raw).hexdigest()
        if got != expected_sha256:
            raise ValueError(f"{path} changed: sha256 {got} != {expected_sha256}")
    return Split(json.loads(raw))
