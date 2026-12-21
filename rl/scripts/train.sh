#!/usr/bin/env bash
# AdaVDR-RL-9B • original 928-example experiment, with configurable paths.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "$0")/.." && pwd)"

export RL_DIR="$HERE"
export ADAVDR_DRY_RUN=0
RUN_DIR="${RUN_DIR:-$HERE/runs/rl}"
export RUN_DIR
export SLIME_MODEL_PATH="${SLIME_MODEL_PATH:-$HERE/../sft/ckpt}"
export SLIME_LOAD_PATH="${SLIME_LOAD_PATH:-$SLIME_MODEL_PATH}"
export MEGATRON_PATH="${MEGATRON_PATH:-$HERE/Megatron-LM}"
export SLIME_PYTHON="${SLIME_PYTHON:-$(command -v python3)}"
export SLIME_TRAIN_DATA="${SLIME_TRAIN_DATA:-$HERE/data/train.jsonl}"
export SLIME_PREPROCESSED_DATA="${SLIME_PREPROCESSED_DATA:-$RUN_DIR/data/preprocessed.jsonl}"
export SLIME_FRAME_DIR="${SLIME_FRAME_DIR:-$RUN_DIR/data/frames}"
export SLIME_CONFIG_PATH="$RUN_DIR/rollout.yaml"
export SLIME_SAVE_PATH="${SLIME_SAVE_PATH:-$RUN_DIR/checkpoints}"
export SLIME_WEIGHT_SYNC_DIR="$RUN_DIR/weight_sync"
export SLIME_SAVE_DEBUG_ROLLOUT_DATA="$RUN_DIR/rollout_pt/{rollout_id}.pt"
export SEARCH_CACHE_DIR="${SEARCH_CACHE_DIR:-$RUN_DIR/cache/search}"
export TRAIN_METHOD=nasa_grpo
export SLIME_RAY_JOB_ADDR="${SLIME_RAY_JOB_ADDR:-http://127.0.0.1:8265}"
export SLIME_JUDGE_URL="${SLIME_JUDGE_URL:-http://127.0.0.1:8000}"
export JUDGE_URL="$SLIME_JUDGE_URL"
export NASA_GRPO_ANCHOR_API_BASE="${NASA_GRPO_ANCHOR_API_BASE:-${SLIME_JUDGE_URL%/}/v1}"
export SERPER_API_KEY="${SERPER_API_KEY:-${SERP_API_KEY:-}}"
export SLIME_USE_WANDB="${SLIME_USE_WANDB:-0}"
export SLIME_WANDB_MODE="${SLIME_WANDB_MODE:-offline}"
export SLIME_WANDB_PROJECT="${SLIME_WANDB_PROJECT:-AdaVDR}"
export SLIME_WANDB_GROUP="${SLIME_WANDB_GROUP:-AdaVDR-RL-9B}"
export SLIME_WANDB_DIR="$RUN_DIR/wandb"
export VIDEO_DECODE_CACHE_DIR="${VIDEO_DECODE_CACHE_DIR:-$RUN_DIR/cache/video_decode}"
export VIDEO_DECODE_CONCURRENCY="${VIDEO_DECODE_CONCURRENCY:-4}"
export VIDEO_DECODE_TIMEOUT="${VIDEO_DECODE_TIMEOUT:-180}"

export NASA_GRPO_ANCHOR_MODEL_NAME="${NASA_GRPO_ANCHOR_MODEL_NAME:-qwen3-vl-235b}"
export NASA_GRPO_AUDIT_LOG="$RUN_DIR/judge/turn_scores.jsonl"
export NASA_GRPO_PROCESS_GAMMA=0
export NASA_GRPO_OUTCOME_WEIGHT=1.0
export NASA_GRPO_TURN_WEIGHT=0.3
# Unnecessary but valid tool calls receive half credit.
export NECESSARY_MAX_NEW_TOKENS="${NECESSARY_MAX_NEW_TOKENS:-256}"
export NECESSARY_POLICY_JSON_ATTEMPTS="${NECESSARY_POLICY_JSON_ATTEMPTS:-2}"
export NECESSARY_VIDEO_MAX_NEW_TOKENS="${NECESSARY_VIDEO_MAX_NEW_TOKENS:-768}"
export NECESSARY_POLICY_TIMEOUT="${NECESSARY_POLICY_TIMEOUT:-180}"
export NECESSARY_JUDGE_MAX_ATTEMPTS="${NECESSARY_JUDGE_MAX_ATTEMPTS:-3}"
export NECESSARY_JUDGE_TIMEOUT="${NECESSARY_JUDGE_TIMEOUT:-120}"
export NECESSARY_JUDGE_RETRY_SECONDS="${NECESSARY_JUDGE_RETRY_SECONDS:-2}"
export NECESSARY_WORK_DIR="${NECESSARY_WORK_DIR:-$RUN_DIR/necessity/work}"
export NECESSARY_IMAGE_SEARCH_LIMIT="${NECESSARY_IMAGE_SEARCH_LIMIT:-10}"
export NECESSARY_IMAGE_SEARCH_TIMEOUT="${NECESSARY_IMAGE_SEARCH_TIMEOUT:-120}"
export NECESSARY_FFMPEG="${NECESSARY_FFMPEG:-ffmpeg}"
export NECESSARY_FFMPEG_TIMEOUT="${NECESSARY_FFMPEG_TIMEOUT:-60}"
export NECESSARY_DEBUG_LOG="${NECESSARY_DEBUG_LOG:-$RUN_DIR/judge/necessity_debug.jsonl}"

export SLIME_NUM_ROLLOUTS="${SLIME_NUM_ROLLOUTS:-1000}"
export SLIME_ROLLOUT_BATCH_SIZE="${SLIME_ROLLOUT_BATCH_SIZE:-8}"
export SLIME_N_SAMPLES_PER_PROMPT="${SLIME_N_SAMPLES_PER_PROMPT:-8}"
export SLIME_GLOBAL_BATCH_SIZE="${SLIME_GLOBAL_BATCH_SIZE:-64}"
export SLIME_SAVE_INTERVAL="${SLIME_SAVE_INTERVAL:-5}"
export SLIME_ACTOR_NUM_NODES="${SLIME_ACTOR_NUM_NODES:-2}"
export SLIME_TRAIN_TP=4
export SLIME_ROLLOUT_TP=1
export SLIME_ROLLOUT_TEMPERATURE=1.0
export BAD_PATTERN_MAX_ATTEMPTS="${BAD_PATTERN_MAX_ATTEMPTS:-3}"
export SLIME_ROLLOUT_MAX_RESPONSE_LEN=6144
export SLIME_MAX_TOKENS_PER_GPU=4096
export SLIME_SGLANG_SERVER_CONCURRENCY=2
export SLIME_OVERLAP_CPU_OPTIMIZER=0
export SLIME_CKPT_FULLY_PARALLEL_LOAD=0
export SLIME_NO_LOAD_OPTIM="${SLIME_NO_LOAD_OPTIM:-1}"
export SLIME_DYNAMIC_SAMPLING_FILTER_PATH=adavdr.rewards.filter.check_nasa_grpo_group


case "${1:-}" in
  --dry-run) export ADAVDR_DRY_RUN=1 ;;
  --prepare-only|'') ;;
  *) echo "Usage: $0 [--dry-run|--prepare-only]" >&2; exit 2 ;;
esac
if [[ "${ADAVDR_DRY_RUN:-0}" != 1 ]]; then
  for var in RUN_DIR SLIME_MODEL_PATH SLIME_LOAD_PATH SLIME_TRAIN_DATA SLIME_PREPROCESSED_DATA SLIME_FRAME_DIR SLIME_SAVE_PATH MEGATRON_PATH SLIME_PYTHON; do
    [[ "${!var}" == /* ]] || { echo "Use an absolute path for $var" >&2; exit 2; }
  done
  [[ -s "$SLIME_TRAIN_DATA" ]] || { echo "Missing raw JSONL: $SLIME_TRAIN_DATA" >&2; exit 1; }
  mkdir -p "$RUN_DIR"/{rollout_pt,weight_sync,logs,judge,data,tool_frames} "$SLIME_FRAME_DIR" \
    "$VIDEO_DECODE_CACHE_DIR" "$NECESSARY_WORK_DIR" "$(dirname "$SLIME_PREPROCESSED_DATA")"
  "$SLIME_PYTHON" - "$HERE/configs/adavdr_9b.yaml" "$SLIME_CONFIG_PATH" "$RUN_DIR/tool_frames" "$SLIME_JUDGE_URL" <<'PY'
from pathlib import Path
import sys, yaml
src, out, frames, url = sys.argv[1:]
config = yaml.safe_load(Path(src).read_text())
config.update(vlm_rollout_work_dir=frames, judge_url=url)
Path(out).write_text(yaml.safe_dump(config, sort_keys=False))
PY
  if [[ ! -s "$SLIME_PREPROCESSED_DATA" || "$SLIME_TRAIN_DATA" -nt "$SLIME_PREPROCESSED_DATA" ]]; then
    "$SLIME_PYTHON" "$RL_DIR/adavdr/data/preprocess.py" \
      --input "$SLIME_TRAIN_DATA" --output "$SLIME_PREPROCESSED_DATA" --frame-dir "$SLIME_FRAME_DIR" \
      --fps 2 --min-frames 4 --max-frames 256 --min-pixels 32768 --max-pixels 65536 \
      --total-pixels 16777216 --workers "${SLIME_PREPROCESS_WORKERS:-16}"
  fi
  if [[ -s "$SLIME_PREPROCESSED_DATA.errors.jsonl" ]]; then
    echo "Preprocessing errors: $SLIME_PREPROCESSED_DATA.errors.jsonl" >&2
    exit 1
  fi
  "$SLIME_PYTHON" "$RL_DIR/adavdr/data/validate_data.py" "$SLIME_TRAIN_DATA" "$SLIME_PREPROCESSED_DATA"
  if [[ "${1:-}" == --prepare-only ]]; then exit 0; fi
  for f in "$SLIME_MODEL_PATH/config.json" "$MEGATRON_PATH/megatron/training/checkpointing.py" "$RL_DIR/train.py"; do
    [[ -s "$f" ]] || { echo "Missing file: $f" >&2; exit 1; }
  done
  if [[ ! -f "$SLIME_LOAD_PATH/config.json" && ! -f "$SLIME_LOAD_PATH/latest_checkpointed_iteration.txt" ]]; then
    echo "SLIME_LOAD_PATH must point to a HF model or a tracked Megatron checkpoint root." >&2; exit 1
  fi
  if [[ -n "${SLIME_CKPT_STEP:-}" && ! -d "$SLIME_LOAD_PATH/$(printf 'iter_%07d' "$SLIME_CKPT_STEP")" ]]; then
    echo "Requested Megatron step does not exist" >&2; exit 1
  fi
fi
source "$HERE/scripts/submit.sh"
