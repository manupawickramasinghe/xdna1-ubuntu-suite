#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Install npu-face's matmul kernels into npu-face-rs/kernels/ from a GitHub
# release, checking every file against npu-face-rs/kernels.sha256 (committed,
# so a modified release asset is rejected).
#
#   scripts/fetch_npu_kernels.sh                 # latest release
#   scripts/fetch_npu_kernels.sh v0.2.0          # a given release tag
#   scripts/fetch_npu_kernels.sh --from FILE     # a local npu-face-kernels.tar.gz
#
# To build the kernels yourself instead: scripts/build_npu_kernels.sh.
set -euo pipefail

REPO_SLUG="${REPO_SLUG:-manupawickramasinghe/xdna1-ubuntu-suite}"
ASSET=npu-face-kernels.tar.gz
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FACE="$ROOT/npu-face-rs"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

if [[ "${1:-}" == "--from" ]]; then
	[[ -n "${2:-}" ]] || { echo "usage: $0 [TAG | --from FILE]" >&2; exit 2; }
	cp "$2" "$tmp/$ASSET"
else
	tag="${1:-latest}"
	if [[ "$tag" == latest ]]; then url="https://github.com/$REPO_SLUG/releases/latest/download/$ASSET"
	else url="https://github.com/$REPO_SLUG/releases/download/$tag/$ASSET"; fi
	echo "Downloading $url"
	curl -fL -o "$tmp/$ASSET" "$url"
fi

# Extract only the files listed in kernels.sha256, then check them before
# anything touches npu-face-rs/kernels/.
mapfile -t files < <(awk '{print $2}' "$FACE/kernels.sha256")
mkdir -p "$tmp/x"
tar -xzf "$tmp/$ASSET" -C "$tmp/x" --no-same-owner --no-same-permissions "${files[@]}"
if ! (cd "$tmp/x" && sha256sum --check --quiet "$FACE/kernels.sha256"); then
	echo "Kernel checksums don't match npu-face-rs/kernels.sha256; nothing installed." >&2
	exit 1
fi

mkdir -p "$FACE/kernels"
for f in "${files[@]}"; do install -m644 "$tmp/x/$f" "$FACE/$f"; done
echo "Installed ${#files[@]} verified files into npu-face-rs/kernels/."
echo "Next: npu-face selftest --model <arcface.onnx> (validates every NPU layer)."
