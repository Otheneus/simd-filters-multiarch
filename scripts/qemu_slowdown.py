#!/usr/bin/env python3
"""Markdown table: same binary, same backend, real arm64 vs QEMU user-mode on x86-64."""
import csv
import sys

def load(path):
    return {(r["filter"], int(r["size"]), r["variant"]): float(r["median_ms"]) for r in csv.DictReader(open(path))}

real, emu = load(sys.argv[1]), load(sys.argv[2])
print("| Filter | Size | Backend | real arm64 (ms) | QEMU (ms) | QEMU slowdown |")
print("|---|---:|---|---:|---:|---:|")
for key in sorted(real, key=lambda k: (k[0], k[1], k[2])):
    if key in emu:
        f, n, v = key
        print(f"| {f} | {n}×{n} | {v} | {real[key]:.3f} | {emu[key]:.3f} | {emu[key] / real[key]:.1f}× |")
