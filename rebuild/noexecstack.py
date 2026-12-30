# Keep the host's non-executable stack policy. Remove the obsolete executable-stack
# request from workspace-local copies of MNN wheel DSOs (do not modify uv's cache or the OS).
import pathlib,struct,os
for pattern in ("_mnncengine*.so","_tools*.so","libMNN*.so"):
 for f in pathlib.Path("venv/lib/python3.11/site-packages").glob(pattern):
  b=bytearray(f.read_bytes());assert b[:6]==b"\x7fELF\x02\x01"
  e=struct.unpack_from("<Q",b,32)[0];size,n=struct.unpack_from("<HH",b,54)
  for i in range(n):
   o=e+i*size;t,flags=struct.unpack_from("<II",b,o)
   if t==0x6474e551 and flags&1:
    struct.pack_into("<I",b,o+4,flags&~1)
    g=f.with_suffix(".noexec.tmp");g.write_bytes(b);g.chmod(f.stat().st_mode & 0o777);g.replace(f);print("made stack non-executable for",f.name)
