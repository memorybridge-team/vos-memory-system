"""Use the same frozen Cutie MEGA weights and FIFO defaults as the DAVIS run."""
from pathlib import Path
from types import SimpleNamespace

from run import load_model

ROOT = Path("/workspace/cutie-p3-20261129")


def nets():
    config = SimpleNamespace(config=ROOT / "upstream/cutie/config", weights=ROOT / "weights")
    return [load_model(size, config) for size in ("small", "base")]
