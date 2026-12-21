#!/usr/bin/env bash
# Convert a tracked native Megatron step with the same Slime actor used for training.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "$0")/.." && pwd)"
[[ $# == 3 && "$1" == /* && "$2" =~ ^[0-9]+$ && "$3" == /* ]] || {
  echo "Usage: $0 /absolute/checkpoints STEP /absolute/new_hf_dir" >&2; exit 2;
}
[[ ! -e "$3" ]] || { echo "Output already exists: $3" >&2; exit 1; }
export SLIME_LOAD_PATH="$1" SLIME_CKPT_STEP="$2" SLIME_EXPORT_HF_ONLY="$3"
export SLIME_NUM_ROLLOUTS=0 SLIME_NO_LOAD_OPTIM=1
exec bash "$HERE/scripts/train.sh"
