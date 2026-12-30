#!/usr/bin/env python3
"""Restore the existing quantized MNN weights from verifiable, raw Git slices."""
import hashlib
import os
from pathlib import Path
import tempfile
import sys

ROOT=Path(__file__).resolve().parent
BUFF=4*1024*1024
WEIGHT=ROOT/"unet.mnn.weight"

def manifest(p):
    d={}
    for ln in p.read_text(encoding="ascii").splitlines():
        h,n=ln.split(maxsplit=1)
        if len(h)!=64 or any(c not in "abcdef0123456789" for c in h) or n in d:
            raise ValueError(f"invalid manifest entry: {n}")
        d[n]=h
    return d

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while b:=f.read(BUFF):
            h.update(b)
    return h.hexdigest()

def require_digest(path, expected):
    if digest(path)!=expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")

def main():
    published=manifest(ROOT/"SHA256SUMS")
    if set(published)!={"unet.mnn","unet.mnn.weight"}:
        raise ValueError("Unexpected model file list")
    require_digest(ROOT/"unet.mnn",published["unet.mnn"])
    if WEIGHT.exists() or WEIGHT.is_symlink():
        require_digest(WEIGHT,published["unet.mnn.weight"])
        print("Existing model matches SHA256SUMS. Ready.")
        return
    parts=manifest(ROOT/"WEIGHT-PARTS.sha256")
    names=sorted(parts)
    expected=[f"weight.parts/part-{i:03d}.bin" for i in range(10)]
    if names!=expected:
        raise ValueError("Missing or unexpected weight slices")
    actual={x.relative_to(ROOT).as_posix() for x in (ROOT/"weight.parts").glob("*.bin")}
    if actual!=set(expected):
        raise ValueError("Unexpected weight slice files on disk")
    total=hashlib.sha256()
    length=0
    temp=None
    try:
        with tempfile.NamedTemporaryFile(dir=ROOT,prefix=".unet.mnn.weight.",suffix=".tmp",delete=False) as out:
            temp=Path(out.name)
            for name in names:
                chunk=hashlib.sha256()
                with (ROOT/name).open("rb") as f:
                    while b:=f.read(BUFF):
                        out.write(b)
                        chunk.update(b); total.update(b); length+=len(b)
                if chunk.hexdigest()!=parts[name]:
                    raise ValueError(f"SHA-256 mismatch: {name}")
                print(f"Verified {name}",flush=True)
            out.flush()
            os.fsync(out.fileno())
        if length!=478772508 or total.hexdigest()!=published["unet.mnn.weight"]:
            raise ValueError("Complete weight verification failed")
        # Atomic no-overwrite publication; another process cannot override an existing file.
        os.link(temp, WEIGHT)
        print(f"Model ready: {WEIGHT} ({length} bytes) SHA-256 {total.hexdigest()}")
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)

if __name__=="__main__":
    try: main()
    except (ValueError,OSError) as e:
        sys.exit(f"Model preparation failed: {e}")
