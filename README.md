# simd-filters-multiarch

My C++17 image-filter library ([simd-image-filters](https://github.com/Otheneus/simd-image-filters):
Gaussian blur, Sobel, bilinear resize) ported from x86 AVX2 to **ARM NEON** and **RISC-V Vector
(RVV 1.0)**, with **runtime CPU-feature dispatch** and a CI matrix that builds and tests
**amd64 and arm64 on real hardware** and **riscv64 under QEMU** on every push.

[![ci](https://github.com/Otheneus/simd-filters-multiarch/actions/workflows/ci.yml/badge.svg)](https://github.com/Otheneus/simd-filters-multiarch/actions/workflows/ci.yml)

## Headline results

| | |
|---|---|
| Gaussian blur on **real arm64** (Neoverse-N2, GitHub runner), 1024×1024 | **7.6× faster** than plain C++ with NEON, **28.7×** with NEON + OpenMP (4 vCPUs) |
| Accuracy vs the plain C++ baseline, every filter, every architecture | **≤ 2 ULP** (max 2.00 Gaussian, 1.00 Sobel and resize) |
| AVX2 vs NEON vs RVV (VLEN 128 / 256 / 1024) | **bit-identical** outputs (same 64-bit hash on all three ISAs) |
| QEMU user-mode vs real arm64, same binary | plain C++ **12–13× slower**, NEON code **14–51× slower**: emulation hides most of the SIMD gain |

## What was built

| Piece | Where |
|---|---|
| NEON backend: 4-lane `float32x4_t`, two vectors per iteration, `vfmaq_f32` / `vsqrtq_f32`; no gather on NEON, so resize loads its samples lane by lane | [src/neon.cpp](src/neon.cpp) |
| RVV backend: vector-length agnostic (`vsetvl` every iteration, LMUL=2, no scalar tails), indexed loads (`vluxei32`) for resize | [src/rvv.cpp](src/rvv.cpp) |
| Runtime dispatch: `Backend::Auto` picks the fastest backend the CPU has, once, at first use: `cpuid` on x86, `AT_HWCAP` (`HWCAP_ASIMD`, the `'V'` bit) on Linux/AArch64 and Linux/RISC-V. `SIF_BACKEND=scalar\|neon\|rvv_openmp\|…` overrides it | [src/dispatch.cpp](src/dispatch.cpp) |
| Per-architecture build: only the target's SIMD file gets ISA flags (`-mavx2 -mfma`, `-march=rv64gcv`); other ISAs are ABI-identical stubs; RVV needs GCC ≥ 14 and is detected with a compile check | [CMakeLists.txt](CMakeLists.txt), [src/isa_stubs.cpp](src/isa_stubs.cpp) |
| Cross toolchains with QEMU as `CMAKE_CROSSCOMPILING_EMULATOR`, so `ctest` runs the arm64/riscv64 test binaries | [cmake/toolchains](cmake/toolchains) |
| `sif_checksum`: FNV-1a hash of the raw float bits of every filter output, compared across architectures in CI | [tools/checksum.cpp](tools/checksum.cpp), [scripts/compare_checksums.py](scripts/compare_checksums.py) |
| ULP metric (`ErrorStats::max_ulp`) and a `TwoUlpRule` test over 9 image sizes for every backend | [src/metrics.cpp](src/metrics.cpp), [tests/test_filters.cpp](tests/test_filters.cpp) |

Because RISC-V V is optional, `rvv.cpp` is compiled with `-march=rv64gcv` but only *called* when
the kernel reports V. The same binary runs on a RISC-V CPU without vectors; CI checks this with
`qemu-riscv64 -cpu rv64,v=false`, where `Auto` falls back to plain C++.

### Why the outputs are bit-identical

Every SIMD backend does the same operations in the same order: one fused multiply-add per Gaussian
tap in tap order, the same Sobel sums, a correctly rounded square root, and resize as
vertical-then-horizontal lerp with an FMA. Tails use `std::fma`, so edge pixels round like the
lanes. IEEE-754 then fixes every result bit, whatever the vector width. The plain C++ baseline
(built with `-ffp-contract=off`, no auto-vectorisation) rounds every multiply and add separately,
so it differs from the SIMD code. That difference is the ≤ 2 ULP below, and the baseline itself is
also identical on all three architectures.

## CI matrix ([ci.yml](.github/workflows/ci.yml))

| Job | Runner | What runs |
|---|---|---|
| amd64 (real hardware) | `ubuntu-24.04` (Xeon 6975P-C) | 95 tests, checksums, benchmark |
| arm64 (real hardware) | `ubuntu-24.04-arm` (Neoverse-N2) | 95 tests, checksums, benchmark |
| arm64 (QEMU) | `ubuntu-24.04` + `qemu-aarch64` | cross-built tests, checksums, the same benchmark, emulated |
| riscv64 (QEMU, VLEN=128) | `qemu-riscv64 -cpu rv64,v=true,vlen=128` | tests, checksums, benchmark |
| riscv64 (QEMU, VLEN=256) | `… vlen=256` | tests, checksums (VLA code at another vector length) |
| riscv64 (QEMU, no V) | `qemu-riscv64 -cpu rv64,v=false` | tests, checksums: dispatch must fall back to plain C++ |
| bit-identical across architectures | | compares all checksum files, fails on any difference |

All 7 jobs pass; every target runs the same 95 tests (`ctest`).

## Results (from CI, `results/`)

Times are medians, ≥ 0.3 s per cell after a warm-up; speed-up is vs plain C++ on the same machine.

### arm64, real hardware: Neoverse-N2, 4 vCPU ([full table](results/bench-arm64-native.md))

| Filter, 1024×1024 | plain C++ | NEON | NEON + OpenMP | max ULP |
|---|---:|---:|---:|---:|
| Gaussian blur (σ=2, 13 taps) | 19.11 ms | 2.50 ms (**7.6×**) | 0.67 ms (**28.7×**) | 2.00 |
| Sobel magnitude | 3.41 ms | 0.88 ms (3.9×) | 0.23 ms (15.2×) | 1.00 |
| Bilinear resize (1.5×) | 4.12 ms | 1.94 ms (2.1×) | 0.52 ms (8.0×) | 1.00 |

At 2048×2048 the Gaussian speed-up drops to 6.1× / 23.6× (each 16 MB float image is larger than the caches, so memory bandwidth starts to matter).

### amd64, real hardware: Xeon 6975P-C, 4 vCPU ([full table](results/bench-amd64-native.md))

| Filter, 1024×1024 | plain C++ | AVX2 | AVX2 + OpenMP | max ULP |
|---|---:|---:|---:|---:|
| Gaussian blur | 18.54 ms | 1.51 ms (12.3×) | 0.95 ms (19.5×) | 2.00 |
| Sobel magnitude | 2.13 ms | 0.44 ms (4.9×) | 0.21 ms (10.3×) | 1.00 |
| Bilinear resize | 2.05 ms | 1.05 ms (1.9×) | 0.55 ms (3.8×) | 1.00 |

NEON does 4 lanes against AVX2's 8, and that shows single-threaded (7.6× vs 12.3×). With OpenMP
the arm64 runner scales further over its 4 vCPUs (28.7× vs 19.5×).

### QEMU vs real hardware ([full table](results/qemu-slowdown-arm64.md))

Same arm64 binary, real Neoverse-N2 vs `qemu-aarch64` user-mode on an x86-64 runner:

| 2048×2048 | plain C++ | NEON | NEON + OpenMP |
|---|---:|---:|---:|
| Gaussian blur | 11.6× slower | 38.2× slower | 65.1× slower |
| Sobel | 13.2× | 50.9× | 91.6× |
| Bilinear resize | 13.3× | 13.9× | 24.1× |

QEMU's TCG translates scalar code well but emulates SIMD instructions much more slowly, so
speed-ups measured under emulation are wrong: Gaussian NEON shows 1.85× under QEMU against 7.6× on
the real chip. QEMU is good for correctness (bit-exact results), not for performance.

### riscv64 (QEMU only)

All tests pass and the outputs are bit-identical to AVX2/NEON at VLEN 128, 256 and 1024. There was
no real RVV hardware to measure on, and under QEMU the RVV code is *slower* than scalar
(0.55–0.83×, [table](results/bench-riscv64-qemu.md)) for the reason above. **No RVV speed-up is
claimed**; that needs a board with RVV 1.0 (e.g. SpacemiT K1 / Banana Pi BPI-F3).

## Build

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build && ctest --test-dir build
./build/sif_bench --sizes 512,1024 --md out.md      # uses every backend this CPU has
SIF_BACKEND=scalar ./build/sif_checksum             # force a backend

# cross-build + test under QEMU (Ubuntu 24.04: g++-aarch64-linux-gnu g++-14-riscv64-linux-gnu qemu-user)
scripts/cross-test.sh aarch64
scripts/cross-test.sh riscv64 -DSIF_QEMU_RISCV_CPU=rv64,v=true,vext_spec=v1.0,vlen=128
```

`docker/Dockerfile.cross` has all toolchains, for building every target on one x86 machine.
CUDA (from the original project) still builds when `nvcc` is present.
