"""Turn macOS 'XSym' fake symlinks in a Hugging Face cache into real files.

Why: HF stores each file once in blobs/ and links to it from snapshots/<rev>/.
On exFAT/FAT drives (no real symlinks) macOS fakes a link as a 1067-byte text
file starting with b"XSym\\n". macOS follows it; Windows and Linux just see text,
so transformers fails with "config.json is not a valid JSON file".

This replaces every XSym file with a copy of its target. Safe to rerun.
Stdlib only, so it runs before anything else is installed.

    python scripts/fix_hf_cache_links.py E:\\hf-cache\\hub          (Windows)
    python scripts/fix_hf_cache_links.py /Volumes/SHARED/hf-cache/hub   (Mac)

Run it after any model is downloaded on the Mac into the SSD cache.
"""
from __future__ import annotations

import os
import shutil
import sys

XSYM_SIZE = 1067
XSYM_MAGIC = b"XSym\n"


def xsym_target(path: str) -> str | None:
    if os.path.islink(path) or os.path.getsize(path) != XSYM_SIZE:
        return None
    with open(path, "rb") as fh:
        data = fh.read(XSYM_SIZE)
    if not data.startswith(XSYM_MAGIC):
        return None
    lines = data.split(b"\n")
    if len(lines) < 4:
        return None
    return lines[3].decode("utf-8")


def main(root: str) -> int:
    if not os.path.isdir(root):
        print(f"not a directory: {root}")
        return 2
    fixed = missing = 0
    for dirpath, _, files in os.walk(root):
        for name in files:
            path = os.path.join(dirpath, name)
            target = xsym_target(path)
            if target is None:
                continue
            src = os.path.normpath(os.path.join(dirpath, target))
            if not os.path.isfile(src):
                print(f"MISSING target for {path} -> {target}")
                missing += 1
                continue
            tmp = path + ".fixing"
            shutil.copyfile(src, tmp)  # copy first, so a crash never loses the link
            os.replace(tmp, path)
            fixed += 1
            print(f"fixed {os.path.relpath(path, root)}")
    print(f"done: {fixed} fixed, {missing} missing targets")
    return 1 if missing else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
