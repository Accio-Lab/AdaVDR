# Supervised fine-tuning

This stage trains a rank-8 LoRA adapter on Qwen3.5-9B and merges it into the base model. To start RL directly, download [AdaVDR-SFT-9B](https://huggingface.co/Accio-Lab/AdaVDR-SFT-9B) using the [RL guide](../rl/README.md).

Run all commands from the repository root. Use separate environments for SFT and RL.

## Environment

The training run used Python 3.11, CUDA 12.8, PyTorch 2.9.1, TorchVision 0.24.1 and eight GPUs on one node. Start with a matching PyTorch installation and the CUDA build tools.

```bash
bash sft/scripts/setup.sh
python -m pip install -r sft/requirements.txt
python -m pip install --no-build-isolation flash-attn==2.8.3
python -m pip install --no-deps -e ./sft/ms-swift
```

The preparation script checks the upstream archive digest and applies the [AdaVDR patch](patches/ms-swift.patch) to [ms-swift at 4591c73](https://github.com/modelscope/ms-swift/tree/4591c739e015756cdba779ed4ed10640c1e8a37e). This includes the Qwen video reader fallback used by the launcher. For offline setup, run `bash sft/scripts/setup.sh /path/to/ms-swift.tar.gz` with the matching GitHub archive. The unpacked framework stays in `sft/ms-swift/` with its [upstream license](patches/ms-swift.LICENSE).

## Training data

Supply your own JSONL file at `sft/data/train.jsonl` or set `DATASET_PATHS`. The released weights used 2,844 demonstrations. The training data and source videos are not included in this repository.

Each row uses the ms-swift multimodal chat format. Keep the user question, assistant decisions, tool requests and tool responses in chronological order. Match `<video>` and `<image>` placeholders to paths in `videos` and `images`. Include the function schemas referenced by the trajectory in `tools`. The [six tool definitions](../rl/adavdr/data/tools.json) provide examples.

A minimal row for checking video loading is shown below. Real training examples include multi-turn tool use.

```json
{"messages":[{"role":"user","content":"<video>What happens to the screen?"},{"role":"assistant","content":"The screen gets brighter."}],"videos":["/shared/videos/demo.mp4"],"images":[],"tools":[]}
```

## Train and merge

```bash
bash sft/scripts/train.sh --dry-run

MODEL_PATH=/shared/models/Qwen3.5-9B \
DATASET_PATHS=/shared/data/part1.jsonl:/shared/data/part2.jsonl \
OUTPUT_DIR=/shared/runs/adavdr-sft \
bash sft/scripts/train.sh
```

`MODEL_PATH` defaults to `Qwen/Qwen3.5-9B`. The [recipe](configs/adavdr_9b.sh) freezes the vision tower and aligner, sets LoRA alpha to 32 and trains for five epochs at a learning rate of 1e-5. It uses sequence parallelism 4, a maximum length of 131,072 tokens, microbatch size 1, gradient accumulation 8 and DeepSpeed ZeRO-2 with CPU offload. Videos use 2 FPS with 4–256 frames. Checkpoints are saved once per epoch. Set `RESUME_FROM_CHECKPOINT` to a native training checkpoint to resume.

Pass the final adapter directory containing `adapter_config.json` and a new output directory.

```bash
bash sft/scripts/merge_lora.sh /shared/runs/adavdr-sft/ADAPTER_DIR /shared/models/AdaVDR-SFT-9B
```

Set `SLIME_MODEL_PATH` to the merged directory for [NASA-GRPO training](../rl/README.md). The merged weights are also ready for [evaluation](../eval/README.md).
