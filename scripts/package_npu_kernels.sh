#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Package npu-face-rs/kernels/ as a release asset for scripts/fetch_npu_kernels.sh.
#
#   scripts/package_npu_kernels.sh            # check against kernels.sha256, write build/npu-face-kernels.tar.gz
#   scripts/package_npu_kernels.sh --update   # after rebuilding the kernels: rewrite kernels.sha256 first
#
# Only package kernels that passed `npu-face selftest`. Then attach the archive
# to the release: gh release upload <tag> build/npu-face-kernels.tar.gz
# (kernels.sha256 must be committed at that tag; fetch checks against it).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FACE="$ROOT/npu-face-rs"
OUT="$ROOT/build/npu-face-kernels.tar.gz"

cd "$FACE"
shopt -s nullglob
kernels=(kernels/mm_bf16_f32_*.xclbin kernels/mm_bf16_f32_*.insts.bin)
(( ${#kernels[@]} )) || { echo "no kernels in npu-face-rs/kernels/ (build them with scripts/build_npu_kernels.sh)" >&2; exit 1; }

if [[ "${1:-}" == "--update" ]]; then
	sha256sum "${kernels[@]}" | LC_ALL=C sort -k2 > kernels.sha256
	echo "Rewrote npu-face-rs/kernels.sha256; commit it with the release."
elif ! sha256sum --check --quiet kernels.sha256; then
	echo "npu-face-rs/kernels/ doesn't match kernels.sha256 (rebuilt kernels? run with --update)" >&2
	exit 1
fi

mapfile -t files < <(awk '{print $2}' kernels.sha256)
mkdir -p "$(dirname "$OUT")"
# Fixed owner, mode and mtime so the same kernels give the same archive.
tar --sort=name --owner=0 --group=0 --numeric-owner --mode=644 --mtime=@0 -cf - "${files[@]}" | gzip -n > "$OUT"
echo "Wrote $OUT ($(stat -c %s "$OUT") bytes, ${#files[@]} files)"
echo "Upload: gh release upload <tag> $OUT"
