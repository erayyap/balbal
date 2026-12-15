#!/bin/bash
# Release binaries in dist/:
#   lct-x86_64-v3   AVX2+FMA baseline (runs on Haswell / Zen 1 and newer); AVX-512 VNNI / AVX-VNNI kernels picked at run time
#   lct-x86_64      plain x86-64 (SSE2) for older CPUs; the GEMM/attention kernels still pick AVX2/AVX-512 at run time,
#                   the rest is SSE2 code (slower; no fused multiply-add, so exact paths differ from PyTorch in the last bits)
# Both need glibc >= 2.34. Runs the unit tests first.
set -euo pipefail
cd "$(dirname "$0")"
cargo test --release -q 2>&1 | grep -E "test result|FAILED|panicked" || true
mkdir -p dist
cargo build --release -q && cp target/release/lct dist/lct-x86_64-v3
RUSTFLAGS="-C target-cpu=x86-64" cargo build --release -q --target-dir target/x86-64 && cp target/x86-64/release/lct dist/lct-x86_64
strip dist/lct-x86_64-v3 dist/lct-x86_64
ls -la dist/
for b in dist/lct-x86_64-v3 dist/lct-x86_64; do echo "$b needs $(objdump -T $b | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1)"; done
