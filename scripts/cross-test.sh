#!/bin/bash
# Configure, build and test one target inside the sif-cross image.
#   scripts/cross-test.sh native|aarch64|riscv64 [extra cmake args...]
# aarch64/riscv64 are cross-compiled and their tests run under QEMU user-mode.
set -euo pipefail
target=$1; shift
src=$(cd "$(dirname "$0")/.." && pwd)
build=${BUILD_ROOT:-$src/build}/$target
mkdir -p "$(dirname "$build")"
tc=()
[ "$target" != native ] && tc=(-DCMAKE_TOOLCHAIN_FILE="$src/cmake/toolchains/$target-linux-gnu.cmake")
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSIF_ENABLE_CUDA=OFF "${tc[@]}" "$@" > "$build.configure.log" 2>&1 \
  || { cat "$build.configure.log"; exit 1; }
grep -E "sif: target" "$build.configure.log"
cmake --build "$build" -j"$(nproc)"
ctest --test-dir "$build" --output-on-failure -j"$(nproc)" | grep -vE "^ *[0-9]+/[0-9]+ Test|Skipped|^s+[0-9]+ - "
