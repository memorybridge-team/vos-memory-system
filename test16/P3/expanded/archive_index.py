"""Read only the end-of-central-directory and directory bytes from an official ZIP."""
import io,json,zipfile,struct,sys,urllib.request
from pathlib import Path
def index(url):
 with urllib.request.urlopen(urllib.request.Request(url,method="HEAD"),timeout=25) as r:
  size=int(r.headers["Content-Length"])
 def chunk(start,n):
  req=urllib.request.Request(url,headers={"Range":f"bytes={start}-{start+n-1}"})
  with urllib.request.urlopen(req,timeout=40) as r:
   if r.status!=206 or not r.headers["Content-Range"].startswith(f"bytes {start}-{start+n-1}/"): raise ValueError("Range mismatch")
   data=r.read(n+1)
   assert len(data)==n
   return data
 end=chunk(size-22,22)
 sig,_,_,_,n,length,start,comment=struct.unpack("<4s4H2IH",end)
 assert sig==b"PK\x05\x06" and comment==0 and length < 10_000_000
 z=chunk(start,length)
 # Rewrite offset to zero so offsets in the parsed input describe the original archive.
 trailer=struct.pack("<4s4H2IH",sig,0,0,n,n,length,0,0)
 with zipfile.ZipFile(io.BytesIO(z+trailer)) as archive:
  return {i.filename:[i.CRC,i.file_size,i.compress_size,i.header_offset] for i in archive.infolist() if not i.is_dir()}
if __name__=="__main__":
 url=sys.argv[1]
 data=index(url)
 Path(sys.argv[2]).write_text(json.dumps(data))
 print(len(data),list(data)[:4])
