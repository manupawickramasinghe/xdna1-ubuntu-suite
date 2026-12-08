#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Publish a GitHub release from origin/main:
#   1. checks the checkout is origin/main, CI passed on it, the tag is new and
#      npu-face-rs/kernels/ matches the committed npu-face-rs/kernels.sha256;
#   2. tags origin/main and pushes the tag;
#   3. creates the release with the NPU kernel archive attached;
#   4. waits for .github/workflows/release.yml to attach the CI-built tools
#      (xdna_stat, xdna-top), then downloads every asset and checks it.
#
#   scripts/release.sh v0.2.0 --title "kernel releases"   # release "v0.2.0: kernel releases"
#   scripts/release.sh v0.2.0 --notes-file notes.md       # text above GitHub's PR list
#   scripts/release.sh v0.2.0 --dry-run                   # every check, nothing published
#
# Run it on the machine that has the validated kernels in npu-face-rs/kernels/
# (the ones that passed `npu-face selftest`). It doesn't use the NPU.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KERNELS_ASSET=npu-face-kernels.tar.gz

die()  { echo "release: $*" >&2; exit 1; }
step() { echo "==> $*"; }
usage() {
	echo "usage: $0 TAG [--title TEXT] [--notes-file FILE] [--dry-run] [--yes]" >&2
	exit "$1"
}

tag="" title="" notes_file="" dry_run=0 assume_yes=0
while (( $# )); do
	case "$1" in
		--title)      (( $# >= 2 )) || usage 2; title="$2"; shift 2;;
		--notes-file) (( $# >= 2 )) || usage 2; notes_file="$(realpath -e "$2" 2>/dev/null)" || die "no such file: $2"; shift 2;;
		--dry-run)    dry_run=1; shift;;
		-y|--yes)     assume_yes=1; shift;;
		-h|--help)    usage 0;;
		-*)           echo "unknown option: $1" >&2; usage 2;;
		*)            [[ -z "$tag" ]] || usage 2; tag="$1"; shift;;
	esac
done
[[ -n "$tag" ]] || usage 2
[[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$ ]] || die "tag must look like v1.2.3 or v1.2.3-rc1, not '$tag'"
for c in git gh sha256sum tar gzip cmp; do command -v "$c" >/dev/null || die "$c not found"; done
gh auth status >/dev/null 2>&1 || die "gh isn't logged in (gh auth login)"
cd "$ROOT"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

# --- checks (nothing is published until all of these pass) -------------------
step "Checking origin/main"
git fetch --quiet origin main
sha="$(git rev-parse origin/main)"
[[ "$(git rev-parse HEAD)" == "$sha" ]] ||
	die "HEAD isn't origin/main ($(git rev-parse --short "$sha")); run: git switch main && git pull --ff-only"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || die "tracked files have uncommitted changes"

git rev-parse -q --verify "refs/tags/$tag" >/dev/null && die "tag $tag already exists locally"
rc=0; git ls-remote --exit-code --tags origin "refs/tags/$tag" >/dev/null || rc=$?
case $rc in
	0) die "tag $tag already exists on origin";;
	2) ;;
	*) die "git ls-remote origin failed";;
esac
gh release view "$tag" >/dev/null 2>&1 && die "release $tag already exists"

step "Checking CI on $(git rev-parse --short "$sha")"
ci="$(gh run list --workflow ci.yml --commit "$sha" --event push \
	--json databaseId,status,conclusion --jq '.[0] // {} | "\(.databaseId) \(.status) \(.conclusion)"')" ||
	die "gh run list failed"
read -r run_id run_status run_conclusion <<<"$ci"
[[ -n "$run_id" && "$run_id" != null ]] || die "no CI run for $sha yet; try again in a minute"
if [[ "$run_status" != completed ]]; then
	echo "    CI run $run_id is $run_status; waiting for it"
	gh run watch "$run_id" --interval 10 >/dev/null || true
	run_conclusion="$(gh run view "$run_id" --json conclusion --jq .conclusion)"
fi
[[ "$run_conclusion" == success ]] ||
	die "CI $run_conclusion on $sha: $(gh run view "$run_id" --json url --jq .url)"

step "Packaging the NPU kernels"
"$ROOT/scripts/package_npu_kernels.sh" | sed '/^Upload:/d'   # this script does the upload
archive="$ROOT/build/$KERNELS_ASSET"

# --- the release ---------------------------------------------------------------
release_title="$tag${title:+: $title}"
tools="xdna1-tools-$tag-linux-x86_64.tar.gz"
pre=()
[[ "$tag" == *-* ]] && pre=(--prerelease)
notes="$tmp/notes.md"
{
	if [[ -n "$notes_file" ]]; then cat "$notes_file"; echo; fi
	cat <<EOF
## Assets

- \`$KERNELS_ASSET\`: npu-face's validated bf16 matmul kernels for XDNA1 NPUs (Phoenix / Hawk Point, PCI \`1022:1502\`). Install them with \`scripts/fetch_npu_kernels.sh $tag\`, which checks every file against the committed \`npu-face-rs/kernels.sha256\`.
- \`$tools\`: \`xdna_stat\` and \`xdna-top\`, built by CI. Checksum in \`SHA256SUMS\`.
EOF
} > "$notes"

echo
echo "Release: $release_title${pre:+ (prerelease)}"
echo "Commit:  $sha $(git log -1 --format=%s "$sha")"
echo "Kernels: $archive"
echo "Notes:"
sed 's/^/  | /' "$notes"
echo "  | (then GitHub's generated list of merged pull requests)"
echo
if (( dry_run )); then
	echo "Dry run: all checks passed, nothing published."
	exit 0
fi
if (( ! assume_yes )); then
	answer=""
	read -r -p "Publish $tag publicly? [y/N] " answer || true
	[[ "$answer" == [yY]* ]] || die "cancelled, nothing published"
fi

step "Tagging $tag and pushing it"
git tag "$tag" "$sha"
git push --quiet origin "refs/tags/$tag" || { git tag -d "$tag" >/dev/null; die "pushing $tag failed"; }

step "Creating the release"
if ! gh release create "$tag" --verify-tag --title "$release_title" --notes-file "$notes" \
	--generate-notes "${pre[@]}" "$archive" 2>"$tmp/create.err"; then
	# release.yml creates the release itself if it gets there first; take it over.
	gh release view "$tag" >/dev/null 2>&1 ||
		{ cat "$tmp/create.err" >&2; die "creating the release failed; $tag is pushed, finish with gh release create"; }
	{ echo; gh release view "$tag" --json body --jq .body; } >> "$notes"
	gh release edit "$tag" --title "$release_title" --notes-file "$notes" "${pre[@]}" >/dev/null
	gh release upload "$tag" "$archive" --clobber
fi

step "Waiting for the release workflow to attach $tools"
run_id=""
for _ in {1..30}; do
	run_id="$(gh run list --workflow release.yml --commit "$sha" --event push \
		--json databaseId,headBranch --jq "map(select(.headBranch == \"$tag\")) | .[0].databaseId // empty")"
	[[ -n "$run_id" ]] && break
	sleep 5
done
[[ -n "$run_id" ]] || die "release.yml didn't start for $tag; check the repository's Actions tab"
gh run watch "$run_id" --exit-status --interval 10 >/dev/null ||
	die "release workflow failed: $(gh run view "$run_id" --json url --jq .url)"

step "Checking the published assets"
mkdir "$tmp/dl"
gh release download "$tag" --dir "$tmp/dl"
for f in "$KERNELS_ASSET" "$tools" SHA256SUMS; do
	[[ -f "$tmp/dl/$f" ]] || die "the release is missing $f"
done
cmp -s "$tmp/dl/$KERNELS_ASSET" "$archive" || die "the uploaded $KERNELS_ASSET differs from $archive"
(cd "$tmp/dl" && sha256sum --check --quiet SHA256SUMS) || die "$tools doesn't match SHA256SUMS"
if (( ! ${#pre[@]} )); then
	latest="$(gh api "repos/{owner}/{repo}/releases/latest" --jq .tag_name)"
	[[ "$latest" == "$tag" ]] ||
		echo "warning: GitHub's latest release is $latest, so scripts/fetch_npu_kernels.sh without a tag fetches that one" >&2
fi

echo
echo "Published $release_title: $(gh release view "$tag" --json url --jq .url)"
