"""Atomic artifacts and reproducibility metadata."""
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import importlib.metadata

import torch

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def save_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    torch.save(value, tmp)
    os.replace(tmp, path)


def signature(path):
    s = Path(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def peak_memory_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def environment():
    return dict(python=sys.version, executable=sys.executable, torch=str(torch.__version__),
                numpy=importlib.metadata.version("numpy"), pillow=importlib.metadata.version("Pillow"),
                platform=platform.platform(), machine=platform.machine(),
                device="cpu", threads=torch.get_num_threads())


def source_hashes(external_roots=()):
    paths = list((ROOT / "src").rglob("*.py")) + [ROOT / "pyproject.toml"]
    for root in external_roots:
        paths.extend(Path(root).rglob("*.py"))
    return {str(p.resolve()): sha(p) for p in sorted(set(paths))}
