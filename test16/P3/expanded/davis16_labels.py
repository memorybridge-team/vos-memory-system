"""Fetch only the 480p label and split members, verifying size/CRC before writing."""
import argparse
import struct
import urllib.request
import zlib
from pathlib import Path
from archive_index import index

URL = "https://cgl.ethz.ch/Downloads/Data/Davis/DAVIS-data.zip"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    entries = {k:v for k,v in index(URL).items()
               if k.startswith(("DAVIS/Annotations/480p/", "DAVIS/ImageSets/480p/"))}
    start = min(v[3] for v in entries.values())
    end = max(v[3]+30+len(k)+v[2]+2048 for k,v in entries.items())
    if end-start > 10_000_000:
        raise ValueError("Unexpected archive layout")
    req = urllib.request.Request(URL,headers={"Range":f"bytes={start}-{end-1}"})
    with urllib.request.urlopen(req,timeout=120) as resp:
        assert resp.status==206 and resp.headers["Content-Range"].startswith(f"bytes {start}-{end-1}/")
        block = resp.read(end-start+1)
    assert len(block)==end-start
    for name,(crc,length,compressed,offset) in entries.items():
        pos = offset-start
        fields = struct.unpack_from("<4s5H3I2H",block,pos)
        assert fields[0]==b"PK\x03\x04"
        pos+=30
        assert block[pos:pos+fields[-2]].decode()==name
        pos+=fields[-2]+fields[-1]
        data=block[pos:pos+compressed]
        if fields[3]==8:
            data=zlib.decompress(data,-15)
        else:
            assert fields[3]==0
        assert len(data)==length and zlib.crc32(data)==crc
        dest=args.out/name.removeprefix("DAVIS/")
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(data)
    print(len(entries),"CRC-verified members from",len(block),"bytes")


if __name__=="__main__":
    main()
