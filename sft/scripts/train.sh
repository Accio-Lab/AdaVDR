#!/usr/bin/env bash
# AdaVDR-SFT-9B • Qwen3.5-9B, single node, 8 GPUs
set -euo pipefail
HERE="$(cd -- "$(dirname -- "$0")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$HERE/data}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-9B}"
OUTPUT_DIR="${OUTPUT_DIR:-$HERE/runs/sft}"
export PYTHONPATH="$HERE/ms-swift${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export FORCE_QWENVL_VIDEO_READER=decord SWIFT_TORCHCODEC_FALLBACK=1
export FPS=2 FPS_MIN_FRAMES=4 FPS_MAX_FRAMES=256 VIDEO_MIN_TOKEN_NUM=32 VIDEO_MAX_TOKEN_NUM=40
export SWIFT_SINGLE_DEVICE_MODE=1 DECORD_EOF_RETRY_MAX=20480 CELOSS_PARALLEL_SIZE=128
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export WANDB_PROJECT="${WANDB_PROJECT:-AdaVDR}" WANDB_MODE="${WANDB_MODE:-disabled}"
export USE_HF="${USE_HF:-1}"
datasets=("$DATA_DIR/train.jsonl")
if [[ -n "${DATASET_PATHS:-}" ]]; then
  IFS=: read -ra datasets <<< "$DATASET_PATHS"
fi
source "$HERE/configs/adavdr_9b.sh"
command=(
  "${SWIFT_BIN:-swift}" sft
  --model "$MODEL_PATH" --model_type qwen3_5 --template qwen3_5 --agent_template qwen3_5
  --dataset "${datasets[@]}" --split_dataset_ratio 0 --dataset_num_proc 4 --dataloader_num_workers 2
  "${SFT_ARGS[@]}"
  --logging_steps 1 --report_to "${REPORT_TO:-none}" --run_name "${WANDB_NAME:-AdaVDR-SFT-9B}"
  --output_dir "$OUTPUT_DIR"
)
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
  command+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
fi
if [[ "${1:-}" == --dry-run ]]; then
  printf '%q ' "${command[@]}"; printf '\n'; exit 0
fi
[[ $# == 0 ]] || { echo "Usage: $0 [--dry-run]" >&2; exit 2; }
for dataset in "${datasets[@]}"; do
  [[ -s "$dataset" ]] || { echo "Missing SFT data: $dataset" >&2; exit 1; }
done
[[ -f "$HERE/ms-swift/swift/__init__.py" ]] || { echo 'Run bash scripts/prepare_framework.sh sft from the repository root' >&2; exit 1; }
exec "${command[@]}"
