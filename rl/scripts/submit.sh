#!/usr/bin/env bash
# Sourced by train.sh after data validation.
set -euo pipefail
MODEL_PATH="$SLIME_MODEL_PATH"
LOAD_PATH="$SLIME_LOAD_PATH"
TRAIN_DATA="$SLIME_PREPROCESSED_DATA"
SAVE_PATH="$SLIME_SAVE_PATH"
WEIGHT_SYNC_DIR="$SLIME_WEIGHT_SYNC_DIR"
CONFIG_PATH="$SLIME_CONFIG_PATH"
TRAIN_TP="${SLIME_TRAIN_TP:-4}"
ROLLOUT_TP="${SLIME_ROLLOUT_TP:-1}"
ACTOR_NUM_NODES="${SLIME_ACTOR_NUM_NODES:-1}"
NUM_ROLLOUTS="${SLIME_NUM_ROLLOUTS:-1}"
ROLLOUT_BATCH_SIZE="${SLIME_ROLLOUT_BATCH_SIZE:-4}"
N_SAMPLES_PER_PROMPT="${SLIME_N_SAMPLES_PER_PROMPT:-4}"
GLOBAL_BATCH_SIZE="${SLIME_GLOBAL_BATCH_SIZE:-4}"
ROLLOUT_TEMPERATURE="${SLIME_ROLLOUT_TEMPERATURE:-0.7}"
ROLLOUT_MAX_RESPONSE_LEN="${SLIME_ROLLOUT_MAX_RESPONSE_LEN:-4096}"
MAX_TOKENS_PER_GPU="${SLIME_MAX_TOKENS_PER_GPU:-4096}"
LOG_PROBS_CHUNK_SIZE="${SLIME_LOG_PROBS_CHUNK_SIZE:-1024}"
SGLANG_SERVER_CONCURRENCY="${SLIME_SGLANG_SERVER_CONCURRENCY:-1}"
LABEL_KEY="${SLIME_LABEL_KEY:-solution}"
SAVE_INTERVAL="${SLIME_SAVE_INTERVAL:-}"
RAY_JOB_ADDR="${SLIME_RAY_JOB_ADDR:-http://127.0.0.1:8265}"
SLIME_ENABLE_THINKING="${SLIME_ENABLE_THINKING:-0}"

if [[ "$SLIME_ENABLE_THINKING" == "1" ]]; then
  CHAT_TEMPLATE_KWARGS='{"enable_thinking": true}'
elif [[ "$SLIME_ENABLE_THINKING" == "0" ]]; then
  CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}'
else
  echo "SLIME_ENABLE_THINKING must be 0 or 1, got: $SLIME_ENABLE_THINKING" >&2
  exit 2
fi

EXTRA_ARGS=()
if [[ -n "${SLIME_CKPT_STEP:-}" ]]; then
  EXTRA_ARGS+=(--ckpt-step "$SLIME_CKPT_STEP")
fi
OPTIMIZER_ARGS=(
  --optimizer-cpu-offload
  --optimizer-offload-fraction 1.0
  --use-precision-aware-optimizer
)
if [[ "${SLIME_OVERLAP_CPU_OPTIMIZER:-1}" == "1" ]]; then
  OPTIMIZER_ARGS+=(--overlap-cpu-optimizer-d2h-h2d)
fi
if [[ "${SLIME_NO_LOAD_OPTIM:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--no-load-optim --no-load-rng)
fi
if [[ "${SLIME_DEBUG_ROLLOUT_ONLY:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--debug-rollout-only)
fi
if [[ -n "${SLIME_SAVE_DEBUG_ROLLOUT_DATA:-}" ]]; then
  EXTRA_ARGS+=(--save-debug-rollout-data "$SLIME_SAVE_DEBUG_ROLLOUT_DATA")
fi
if [[ -n "${SLIME_SAVE_DEBUG_TRAIN_DATA:-}" ]]; then
  EXTRA_ARGS+=(--save-debug-train-data "$SLIME_SAVE_DEBUG_TRAIN_DATA")
fi
if [[ -n "${SLIME_DYNAMIC_SAMPLING_FILTER_PATH:-}" ]]; then
  EXTRA_ARGS+=(--dynamic-sampling-filter-path "$SLIME_DYNAMIC_SAMPLING_FILTER_PATH")
fi
TRAIN_METHOD="${TRAIN_METHOD:-nasa_grpo}"
if [[ "$TRAIN_METHOD" == "nasa_grpo" ]]; then
  : "${NASA_GRPO_ANCHOR_API_BASE:?required for TRAIN_METHOD=nasa_grpo}"
  : "${NASA_GRPO_ANCHOR_MODEL_NAME:?required for TRAIN_METHOD=nasa_grpo}"
  EXTRA_ARGS+=(
    --custom-advantage-function-path adavdr.advantage.nasa_grpo.compute_nasa_grpo_advantages
    --custom-reward-post-process-path adavdr.rewards.normalize.post_process
    --disable-rewards-normalization
  )
elif [[ "$TRAIN_METHOD" != "grpo" ]]; then
  echo "TRAIN_METHOD must be nasa_grpo or grpo, got: $TRAIN_METHOD" >&2
  exit 2
fi
if [[ "${SLIME_USE_WANDB:-0}" == "1" ]]; then
  EXTRA_ARGS+=(
    --use-wandb
    --wandb-mode "${SLIME_WANDB_MODE:-online}"
    --wandb-project "${SLIME_WANDB_PROJECT:-AdaVDR}"
    --wandb-group "${SLIME_WANDB_GROUP:-AdaVDR-RL-9B}"
    --wandb-dir "${SLIME_WANDB_DIR:-$SAVE_PATH/wandb}"
    --disable-wandb-random-suffix
    --log-multi-turn
    --log-passrate
  )
fi
if [[ -n "$SAVE_INTERVAL" ]]; then
  EXTRA_ARGS+=(--save "$SAVE_PATH" --save-interval "$SAVE_INTERVAL")
  if [[ "${SLIME_NO_SAVE_OPTIM:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--no-save-optim)
  fi
fi

source "$RL_DIR/configs/qwen3.5-9B.sh"

export PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NVTE_CPU_OFFLOAD_V1=1
export SLIME_LAZY_MULTIMODAL_LOADING=1
export SLIME_SAVE_INITIAL_CHECKPOINT="${SLIME_SAVE_INITIAL_CHECKPOINT:-0}"
export SLIME_INIT_ONLY="${SLIME_INIT_ONLY:-0}"
export SLIME_SKIP_INITIAL_WEIGHT_UPDATE="${SLIME_SKIP_INITIAL_WEIGHT_UPDATE:-0}"
export SLIME_OPTIMIZER_OBJECT_COLLECTIVE_GLOO="${SLIME_OPTIMIZER_OBJECT_COLLECTIVE_GLOO:-1}"
export SLIME_CKPT_FULLY_PARALLEL_LOAD="${SLIME_CKPT_FULLY_PARALLEL_LOAD:-1}"
export TORCH_NCCL_ENABLE_MONITORING="${TORCH_NCCL_ENABLE_MONITORING:-0}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_SOCKET_RETRY_CNT="${NCCL_SOCKET_RETRY_CNT:-100}"
export NCCL_SOCKET_RETRY_SLEEP_MSEC="${NCCL_SOCKET_RETRY_SLEEP_MSEC:-1000}"
export PYTHONPATH="$RL_DIR:$MEGATRON_PATH${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_PREFIX="$("$SLIME_PYTHON" -c 'import sys; print(sys.prefix)')"
PYTHON_VERSION="$("$SLIME_PYTHON" -c 'import sys; print(f"python{sys.version_info.major}.{sys.version_info.minor}")')"
export CUDNN_PATH="${CUDNN_PATH:-$PYTHON_PREFIX/lib/$PYTHON_VERSION/site-packages/nvidia/cudnn}"
export LD_LIBRARY_PATH="$CUDNN_PATH/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cd "$RL_DIR"
args=(
  "$SLIME_PYTHON" "$RL_DIR/train.py"
  --actor-num-nodes "$ACTOR_NUM_NODES"
  --actor-num-gpus-per-node 8
  "${MODEL_ARGS[@]}"
  --train-backend megatron
  --hf-checkpoint "$MODEL_PATH"
  --load "$LOAD_PATH"
  --prompt-data "$TRAIN_DATA"
  --input-key messages
  --label-key "$LABEL_KEY"
  --metadata-key metadata
  --tool-key tools
  --multimodal-keys '{"image":"images"}'
  --apply-chat-template
  --apply-chat-template-kwargs "$CHAT_TEMPLATE_KWARGS"
  --custom-config-path "$CONFIG_PATH"
  --custom-generate-function-path adavdr.rollout.generate.generate
  --custom-rollout-log-function-path adavdr.rollout.logger.log_rollout_step
  --start-rollout-id "${SLIME_START_ROLLOUT_ID:-0}"
  --num-epoch 1
  --num-rollout "$NUM_ROLLOUTS"
  --rollout-batch-size "$ROLLOUT_BATCH_SIZE"
  --n-samples-per-prompt "$N_SAMPLES_PER_PROMPT"
  --rollout-max-response-len "$ROLLOUT_MAX_RESPONSE_LEN"
  --rollout-temperature "$ROLLOUT_TEMPERATURE"
  --sglang-server-concurrency "$SGLANG_SERVER_CONCURRENCY"
  --global-batch-size "$GLOBAL_BATCH_SIZE"
  --advantage-estimator grpo
  --kl-loss-coef 0.0
  --kl-coef 0.0
  --optimizer adam
  "${OPTIMIZER_ARGS[@]}"
  --lr 1e-6
  --lr-decay-style constant
  --weight-decay 0.1
  --tensor-model-parallel-size "$TRAIN_TP"
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --sequence-parallel
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
  --micro-batch-size 1
  --use-dynamic-batch-size
  --max-tokens-per-gpu "$MAX_TOKENS_PER_GPU"
  --log-probs-chunk-size "$LOG_PROBS_CHUNK_SIZE"
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --attention-backend flash
  --multimodal-load-workers 8
  --megatron-to-hf-mode raw
  --update-weight-mode full
  --update-weight-transport disk
  --update-weight-disk-dir "$WEIGHT_SYNC_DIR"
  --rollout-num-gpus-per-engine "$ROLLOUT_TP"
  --sglang-mem-fraction-static 0.45
  --sglang-enable-weights-cpu-backup
  --sglang-cuda-graph-bs 1 2 4
  --sglang-mm-process-config '{"video":{"fps":2,"min_frames":4,"max_frames":256,"min_pixels":32768,"max_pixels":65536,"total_pixels":16777216}}'
  --sglang-limit-mm-data-per-request '{"video":1}'
  --judge-url "$JUDGE_URL"
  "${EXTRA_ARGS[@]}"
  --colocate
)
if [[ "${ADAVDR_DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${args[@]}"; printf '\n'
  exit 0
fi
exec "$SLIME_PYTHON" "$HERE/scripts/submit_job.py" "$RAY_JOB_ADDR" "${args[@]}"
