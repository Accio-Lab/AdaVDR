#!/usr/bin/env bash
# Restore a pinned upstream archive with the changes used by AdaVDR.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
case "${1:-}" in
  sft)
    repo=modelscope/ms-swift
    rev=4591c739e015756cdba779ed4ed10640c1e8a37e
    sha=2455c2f80703a47315f22d415446e4c188a46e82af19f615bcf398ddc0309e81
    ;;
  rl)
    repo=NVIDIA/Megatron-LM
    rev=1dcf0dafa884ad52ffb243625717a3471643e087
    sha=aa112700d8fbbfc5af4f2482e65073719eef03c337864bce81c1db884ac4ab0a
    ;;
  *) echo "Usage: $0 sft|rl [local.tar.gz]" >&2; exit 2 ;;
esac
name="${repo##*/}"
target="$root/$1/$name"
patch="$root/$1/patches/$name.patch"
stamp="$rev $(sha256sum < "$patch" | cut -d' ' -f1)"
if [[ -e "$target" ]]; then
  if [[ -f "$target/.adavdr-version" && "$(cat "$target/.adavdr-version")" == "$stamp" ]]; then
    echo "$name already prepared at $target"
    exit 0
  fi
  echo "Move the existing directory before preparing a new version: $target" >&2
  exit 1
fi
work="$(mktemp -d "$root/$1/.prepare-XXXXXXXX")"
trap 'rm -rf -- "$work"' EXIT
archive="${2:-$work/upstream.tar.gz}"
if [[ -z "${2:-}" ]]; then
  curl -fsSL --retry 3 "https://codeload.github.com/$repo/tar.gz/$rev" -o "$archive"
fi
if [[ "$(sha256sum < "$archive" | cut -d' ' -f1)" != "$sha" ]]; then
  echo "Archive checksum mismatch for $name at $rev" >&2
  exit 1
fi
mkdir "$work/src"
tar -xzf "$archive" -C "$work/src" --strip-components=1
(
  cd "$work/src"
  export GIT_CEILING_DIRECTORIES="$work"
  git apply --check --no-index "$patch"
  git apply --no-index "$patch"
  printf '%s\n' "$stamp" > .adavdr-version
)
mv -T "$work/src" "$target"
echo "Prepared $name $rev in $target"
