#!/usr/bin/env python3
"""Compare sif_checksum outputs from several architectures.

Pass:  plain C++ hashes are equal everywhere, and every SIMD backend (AVX2, NEON, RVV, single or
threaded) produces the same hashes as every other one, on every architecture.
"""
import re
import sys

plain, simd = {}, {}
for path in sys.argv[1:]:
    arch = re.sub(r".*checksum-(.*)\.txt$", r"\1", path)
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        name, *rest = re.split(r"\s{2,}|\s(?=gaussian=)", line.strip(), maxsplit=1)
        hashes = rest[0] if rest else ""
        (plain if name == "plain C++" else simd).setdefault(hashes, []).append(f"{arch}/{name}")

ok = True
for title, groups in (("plain C++", plain), ("SIMD backends", simd)):
    print(f"{title}: {len(groups)} distinct result(s)")
    for hashes, who in groups.items():
        print(f"  {hashes}\n    <- {', '.join(who)}")
    ok &= len(groups) <= 1
print("bit-identical across architectures" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
