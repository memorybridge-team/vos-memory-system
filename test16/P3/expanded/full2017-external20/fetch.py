"""Resume the official DAVIS download in independently verified byte ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
from subprocess import run
import tempfile
from zipfile import ZipFile

from prepare import DAVIS_BYTES

URL = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"
CHUNK = 8 * 1024**2


def acquire(assets, start):
    end = min(start+CHUNK, DAVIS_BYTES)-1
    name = assets/f"offset-{start:09d}.part"
    extent = end-start+1
    if name.exists() and name.stat().st_size == extent:
        return name
    with tempfile.NamedTemporaryFile(dir=assets) as temp, tempfile.NamedTemporaryFile() as headers:
        run(["curl","-fsSL","--retry","4","--connect-timeout","15","--max-time","180",
             "--range",f"{start}-{end}","--dump-header",headers.name,"--output",temp.name,
             URL+f"?p3range={start}"],check=True)
        expected = f"content-range: bytes {start}-{end}/{DAVIS_BYTES}"
        if temp.file.seek(0,2) != extent or expected not in Path(headers.name).read_text().lower().splitlines():
            raise ValueError(f"Wrong response for bytes {start}-{end}")
        tmp = name.with_suffix(".ready")
        shutil.copyfile(temp.name,tmp)
        tmp.replace(name)
    print("downloaded",start,end,flush=True)
    return name


def fetch(assets):
    archive = assets/"DAVIS-2017-trainval-480p.zip"
    if archive.exists() and archive.stat().st_size == DAVIS_BYTES:
        return
    with ThreadPoolExecutor(max_workers=10) as pool:
        files = list(pool.map(lambda offset: acquire(assets,offset), range(0,DAVIS_BYTES,CHUNK)))
    partial = archive.with_suffix(".joining")
    with partial.open("wb") as out:
        for path in files:
            with path.open("rb") as part:
                shutil.copyfileobj(part,out)
    with ZipFile(partial) as zf:
        bad = zf.testzip()
        if bad:
            raise ValueError(f"ZIP integrity check failed in {bad}")
    partial.replace(archive)
    for path in files:
        path.unlink()
    print(f"Archive verified at {archive}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("assets",type=Path)
    fetch(ap.parse_args().assets)
