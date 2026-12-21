# NASA-GRPO training

Start with the merged [AdaVDR-SFT-9B](https://huggingface.co/Accio-Lab/AdaVDR-SFT-9B) policy. The released [AdaVDR-RL-9B](https://huggingface.co/Accio-Lab/AdaVDR-RL-9B) is the Hugging Face export of step 39. To run the released policy directly, see [evaluation](../eval/README.md).

All commands below run from the repository root.

## Where to read the algorithm

| Component | Implementation |
| --- | --- |
| Sampling and tool calls | [Multi-turn rollout](adavdr/rollout/generate.py), [environment](adavdr/tools/env.py), [retrieval providers](adavdr/tools/providers.py) |
| Segment-guided evidence reward | [Judge each turn against the target clues](adavdr/rewards/evidence.py) |
| Model-conditioned necessity | [Probe logic](adavdr/necessity/necessary.py) and [policy and judge adapters](adavdr/necessity/production.py) |
| Tool-type normalization | [Normalize rewards before data-parallel sharding](adavdr/rewards/normalize.py) |
| Tool-level credit | [Construct the token-aligned advantage](adavdr/advantage/nasa_grpo.py) |
| Training and export | [Slime entry point](train.py), [Qwen3.5-VL model](slime_plugins/models/qwen3_5_vl.py), [launch arguments](scripts/submit.sh) |

The policy receives outcome credit across assistant tokens. Process credit is local to the tool action that found new evidence. A valid call that the policy could bypass earns half credit before normalization. The recipe weights the outcome by 1.0 and the process signal by 0.3, with process discount 0.

## Environment

Use a dedicated Python 3.11 environment on a Ray cluster. The original setup used two nodes with eight GPUs each, CUDA 12.8, PyTorch 2.9.1, TorchVision 0.24.1, Triton 3.5.1, NVIDIA Apex, Transformer Engine 2.8.0, FlashAttention 2.8.1, FlashInfer 0.6.3 and FFmpeg. Prepare the CUDA extensions for your hardware first. The [requirements](requirements.txt) list the main Python dependencies and assume a compatible GPU runtime.

```bash
bash rl/scripts/setup.sh
python -m pip install -r rl/requirements.txt
hf download Accio-Lab/AdaVDR-SFT-9B --local-dir sft/ckpt
```

The preparation script verifies the [Megatron-LM archive](https://github.com/NVIDIA/Megatron-LM/tree/1dcf0dafa884ad52ffb243625717a3471643e087) and applies [the training patch](patches/Megatron-LM.patch) in `rl/Megatron-LM/`. For offline setup, run `bash rl/scripts/setup.sh /path/to/Megatron-LM.tar.gz` with the matching GitHub archive. Use Git, curl, GNU tar and sha256sum on Linux. The launcher puts the included [Slime source](slime/) and the patched Megatron checkout on `PYTHONPATH`. See [framework notes](NOTICE.md).

Mount the repository, Python environment, checkpoint directories, training data and output directory at identical absolute paths on every node. To use your own [merged SFT model](../sft/README.md), skip the download and set `SLIME_MODEL_PATH` to its absolute path.

## Data and preprocessing

The released run used 928 questions. Bring your own annotated videos and JSONL. The [offline test](tests/test_training.py) constructs a small example. Each raw row needs the following fields.

- A unique `sample_id`, an absolute `video_path`, `question`, `solution` and a `messages` list ending with the user question.
- Target clues in `expected_entities`, `evidence_entities` or `core_clues`. Each usable entity has a `canonical` label or `name`.
- A version-2 `necessary_probe` with `knowledge_query`, `expected_answer`, `visual_probes` and `reference_segments`. Match each visual probe to its reference segment by `entity_index`. See [schema validation](adavdr/data/validate_data.py).
- Optional `tools`. The preprocessor supplies the [six default schemas](adavdr/data/tools.json) when omitted.

```bash
export RUN_DIR=/shared/runs/adavdr-rl
export SLIME_TRAIN_DATA=/shared/data/train.jsonl
bash rl/scripts/preprocess.sh
bash rl/scripts/train.sh --dry-run
```

Preprocessing samples 2 FPS with a limit of 4–256 frames per video. It writes frames and validated JSONL under `$RUN_DIR/data`. Use a fresh run directory when changing datasets. The training launcher can also prepare the data automatically. To reuse processed JSONL, set `SLIME_PREPROCESSED_DATA` and keep the raw annotations available for validation.

## Services and training

Copy [the example environment](.env.example) to `rl/.env` and edit the service addresses. Start Ray and configure the network interfaces for your cluster. Set `SLIME_RAY_JOB_ADDR` to the dashboard URL. All workers must be able to reach the judge and rollout services.

- `SLIME_JUDGE_URL` should serve `/generate`. `NASA_GRPO_ANCHOR_API_BASE` should serve `/chat/completions`. Set `NASA_GRPO_ANCHOR_MODEL_NAME` to the deployed judge model.
- Supply search credentials privately, including `YDC_API_KEY` and `SERPER_API_KEY`. Image search also needs `OSS_ENDPOINT`, `OSS_BUCKET`, `OSS_PUBLIC_BASE_URL`, `OSS_ACCESS_KEY_ID` and `OSS_ACCESS_KEY_SECRET`.
- The image search tool temporarily uploads selected video crops and sends public URLs to search providers. Use only data approved for external processing. [Ray submission](scripts/submit_job.py) forwards selected credentials to workers. Use a trusted cluster and keep secrets out of version control.

```bash
source rl/.env
SLIME_NUM_ROLLOUTS=40 bash rl/scripts/train.sh
ray job logs --address="$SLIME_RAY_JOB_ADDR" JOB_ID
```

The command requests 40 rollouts numbered 0–39. The original launcher defaults to 1,000 rollouts and saves every five. The [configuration](configs/adavdr_9b.yaml) allows 20 turns. The training batch contains eight questions with eight completions each, training TP 4, rollout TP 1, learning rate 1e-6 and a maximum response of 6,144 tokens. Logging to W&B is disabled by default.

## Initialization, resume and export

The public launcher initializes directly from the SFT Hugging Face model. The original job used the same initialization in native TP4 format. To use a native checkpoint, set `SLIME_LOAD_PATH` to its root containing `latest_checkpointed_iteration.txt`. Keep `SLIME_MODEL_PATH` pointed at the HF configuration and tokenizer.

For a true resume, use a native checkpoint containing optimizer and RNG states and set the next rollout ID. The published HF weights contain model parameters only.

```bash
SLIME_LOAD_PATH=/shared/runs/adavdr-rl/checkpoints \
SLIME_CKPT_STEP=39 SLIME_START_ROLLOUT_ID=40 SLIME_NO_LOAD_OPTIM=0 \
RUN_DIR=/shared/runs/adavdr-rl-resumed bash rl/scripts/train.sh
```

To export a native step, use the configured Ray cluster, data and training environment with a new output directory.

```bash
bash rl/scripts/export_hf.sh /shared/runs/adavdr-rl/checkpoints 39 /shared/models/AdaVDR-RL-9B
```

## CPU checks

With CPU PyTorch, NumPy, OpenCV, PyYAML, aiohttp, httpx, json5, Pillow and pytest installed, run the following without a Ray job, model download or external judge.

```bash
PYTHONPATH="$PWD/rl" python -m pytest -q rl/tests
```
