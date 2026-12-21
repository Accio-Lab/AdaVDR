#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "$0")/.." && pwd)"
export PYTHONPATH="$HERE/ms-swift${PYTHONPATH:+:$PYTHONPATH}"
export USE_HF="${USE_HF:-1}"
[[ $# == 1 || $# == 2 ]] || { echo "Usage: $0 ADAPTER_DIR [NEW_OUTPUT_DIR]" >&2; exit 2; }
out="${2:-$HERE/runs/merged_epoch5}"
[[ -s "$1/adapter_config.json" ]] || { echo 'Expected a LoRA checkpoint directory' >&2; exit 1; }
[[ ! -e "$out" ]] || { echo "Output already exists: $out" >&2; exit 1; }
exec "${SWIFT_BIN:-swift}" export --adapters "$1" --merge_lora true --output_dir "$out"
