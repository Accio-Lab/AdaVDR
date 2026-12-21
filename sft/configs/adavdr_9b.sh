#!/usr/bin/env bash
# Qwen3.5-9B LoRA training recipe, sourced by scripts/train.sh.
SFT_ARGS=(
  --tuner_type lora --lora_rank 8 --lora_alpha 32 --target_modules all-linear
  --freeze_vit true --freeze_aligner true --loss_scale default+ignore_empty_think
  --torch_dtype bfloat16 --attn_impl flash_attn --max_length 131072
  --deepspeed zero2_offload --sequence_parallel_size 4 --padding_free true
  --gradient_checkpointing true --vit_gradient_checkpointing true --torch_empty_cache_steps 1
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 --gradient_accumulation_steps 8
  --learning_rate 1e-5 --warmup_ratio 0.05 --num_train_epochs 5
  --eval_strategy no --save_strategy epoch --save_total_limit 10 --load_best_model_at_end false
)
