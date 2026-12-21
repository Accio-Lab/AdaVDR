<div align="center">
  <h1>AdaVDR: Adaptive Tool Use and Reflection for Video Deep Research</h1>

  <p>
    <a href="https://github.com/xtong-zhang">Xintong Zhang</a><sup>1,2,*</sup>,
    <a href="https://scholar.google.com/citations?user=3hzR8qQAAAAJ&amp;hl=zh-CN">Xiaomeng Fan</a><sup>1,2,*</sup>,
    <a href="https://scholar.google.com/citations?user=2VhjOykAAAAJ&amp;hl=zh-CN">Shilin Yan</a><sup>1</sup>,
    <a href="https://accio-lab.github.io/AdaVDR/">Ekko He</a><sup>1</sup>,
    <a href="https://scholar.google.com/citations?user=PbA_HO0AAAAJ&amp;hl=zh-CN">Zicheng Liu</a><sup>1</sup>,
    <a href="https://github.com/Accio-Lab/AdaVDR">Zijian Zou</a><sup>1</sup>,
    <a href="https://accio-lab.github.io/AdaVDR/">Guannan Zhang</a><sup>1</sup><br>
    <a href="https://scholar.google.com/citations?user=MUF2MeAAAAAJ&amp;hl=en">Yuwei Wu</a><sup>2</sup>,
    <a href="https://zhigao2017.github.io/">Zhi Gao</a><sup>2,†</sup>,
    <a href="https://hellwayxue.github.io/">Hongwei Xue</a><sup>1,†</sup>
  </p>

  <p>
    <sup>1</sup>Accio Team, Alibaba Group<br>
    <sup>2</sup>Beijing Key Laboratory of Intelligent Information Technology, School of Computer Science &amp; Technology, Beijing Institute of Technology<br>
  </p>

  <p><sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Corresponding author</p>

  <br>

  <a href="https://accio-lab.github.io/AdaVDR/">
    <img src="https://img.shields.io/badge/Project-Page-black?logo=googlechrome" alt="Project Page">
  </a>
  <a href="paper/AdaVDR.pdf"><img src="https://img.shields.io/badge/Paper-Latest-blue" alt="Latest Paper"></a>
  <a href="https://arxiv.org/pdf/2608.25559">
    <img src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg" alt="Paper">
  </a>
  <a href="https://huggingface.co/datasets/Accio-Lab/VDR-EE-Benchmark">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97-VDR--EE%20Benchmark-yellow" alt="VDR-EE Benchmark" title="Open the VDR-EE Benchmark on Hugging Face">
  </a>
  <a href="https://huggingface.co/Accio-Lab/AdaVDR-SFT-9B">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97-AdaVDR--SFT--9B-yellow" alt="AdaVDR-SFT-9B" title="Open the AdaVDR-SFT-9B checkpoint on Hugging Face">
  </a>
  <a href="https://huggingface.co/Accio-Lab/AdaVDR-RL-9B">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97-AdaVDR--RL--9B-yellow" alt="AdaVDR-RL-9B" title="Open the AdaVDR-RL-9B checkpoint on Hugging Face">
  </a>
</div>

<p align="center">
  <a href="#model-checkpoints">Checkpoints</a> ·
  <a href="#supervised-fine-tuning">SFT training</a> ·
  <a href="#reinforcement-learning-with-nasa-grpo">RL training</a> ·
  <a href="eval/README.md">Evaluation</a>
</p>

# 🔥 News

- [2026/12] We released the [SFT](sft/README.md) and [NASA-GRPO](rl/README.md) training code and both [9B checkpoints](#model-checkpoints).
- [2026/12] Our paper **AdaVDR** has been accepted at **ICLR 2027**! 🎉
- [2026/10] We released the **[VDR-EE benchmark](https://huggingface.co/datasets/Accio-Lab/VDR-EE-Benchmark)** and evaluation code.
- [2026/10] We updated our paper, with the main update being the RL algorithm **NASA-GRPO**, a necessity-aware segment-guided credit assignment method, improving accuracy over the SFT model by **14.0 percentage points on VideoDR** and **7.2 percentage points on VDR-EE**.
- [2026/08] We released the AdaVDR paper on arXiv.

# TODO List

Release progress is tracked below:

- [x] Release the paper
- [x] Release the VDR-EE benchmark and evaluation code
- [x] Release AdaVDR model weights
- [x] Release SFT and RL training code
- [ ] Release training data

# Overview

Video deep research answers complex questions by jointly understanding video content and retrieving external knowledge from the open Web. Existing agents often follow fixed tool-use workflows, even though different questions, videos, and model capabilities require different strategies. Unnecessary grounding and retrieval increase latency and expose the reasoning process to additional errors, while unreliable intermediate evidence may propagate through subsequent steps.

We propose **AdaVDR**, an agent that adaptively selects tools and revises unreliable intermediate results. We develop these capabilities through two complementary components:

- **Data Construction:** We construct task-specific evidence-acquisition trajectories and apply model-conditioned tool necessity filtering to remove calls the base model can bypass. SFT on 2.9K verified trajectories initializes adaptive tool use and reflection.
- **RL Training — NASA-GRPO:** Our algorithm combines segment-guided evidence rewards, model-conditioned necessity weighting, and tool-type reward normalization to reward useful, necessary evidence acquisition. Beyond SFT, NASA-GRPO improves VideoDR accuracy from **52.00% to 66.00% (+14.00 percentage points)** and VDR-EE accuracy from **48.00% to 55.20% (+7.20 percentage points)**.

## Training Curves

The three panels compare **GRPO**, the variant **without necessity weighting**, and **NASA-GRPO**. NASA-GRPO maintains a higher smoothed rollout reward toward the end of the displayed training window. The curves complement the held-out accuracy results below.

<div align="center">
  <img src="assets/training_curves.png" alt="GRPO, no-necessity-weight, and NASA-GRPO training curves" width="100%">
</div>

Pale and dark lines show raw and smoothed rewards. The curve without necessity weighting is approximately digitized from the training-dashboard screenshot.

# AdaVDR

## Adaptive Video Deep Research Agent

Rather than enforcing a fixed sequence of temporal grounding, timestamp grounding, spatial grounding, image search, Web search, and page visits, AdaVDR constructs task-specific and capability-specific reasoning trajectories. For example, it can skip temporal grounding when the relevant frame is directly identifiable, skip image search when an entity is already recognized, or skip Web search when the required knowledge is available internally.

When newly acquired evidence is irrelevant, inconsistent, or insufficient, AdaVDR identifies whether the failure originates from grounding or retrieval. It then selectively retries the corresponding step instead of restarting or reflecting after every interaction.

<div align="center">
  <img src="assets/overview.png" alt="AdaVDR overview" width="90%">
</div>

## Data Construction

We develop a video deep research data construction pipeline with two main stages:

1. **QA generation:** discover retrieval-relevant entities and events from diverse videos, acquire detailed information through grounding and external retrieval, and construct questions that require both video evidence and external knowledge.
2. **Trajectory generation:** organize the evidence-acquisition process into executable, task-specific tool-use trajectories and refine invalid dependencies, parameters, and search results.

The pipeline further applies **model-conditioned tool necessity filtering** using **Qwen3.5-9B**, the base model that initializes AdaVDR-9B. Given the information available before a tool call, the target model is tested on whether it can obtain the expected result directly. Redundant tools or tool chains are removed, producing trajectories tailored to the target model's own capabilities.

<div align="center">
  <img src="assets/data_collection.png" alt="AdaVDR data construction pipeline" width="95%">
</div>

## VDR-EE Benchmark

The benchmark is available on [Hugging Face](https://huggingface.co/datasets/Accio-Lab/VDR-EE-Benchmark).

We introduce **VDR-EE**, a manually verified benchmark for entity-centric and event-centric video deep research. It contains **250 questions** across seven domains:

Culture, Entertainment, Industry, News, Scene understanding, Science, and Sports.

Every question requires both video evidence and external knowledge. The benchmark contains **153 entity-centric questions** and **97 event-centric questions**. Entity questions are grouped by the number of target entities, while event questions are grouped by target-event duration, enabling fine-grained evaluation across different video research patterns.

<div align="center">
  <img src="assets/VDR_EE_domainsstats.png" alt="VDR-EE domain distribution and benchmark statistics" width="100%">
</div>

VDR-EE covers single- and multi-entity questions as well as short-, medium-, and long-event questions. Representative examples are shown below.

<div align="center">
  <img src="assets/VDR_EE_cases.png" alt="Representative VDR-EE benchmark cases" width="100%">
</div>

## Model checkpoints

| Model | Training stage | Hugging Face | Training code |
| --- | --- | --- | --- |
| AdaVDR-SFT-9B | Supervised fine-tuning, merged epoch 5 | [Download](https://huggingface.co/Accio-Lab/AdaVDR-SFT-9B) | [SFT guide](sft/README.md) |
| AdaVDR-RL-9B | NASA-GRPO, step 39 | [Download](https://huggingface.co/Accio-Lab/AdaVDR-RL-9B) | [RL guide](rl/README.md) |

Both checkpoints contain the full BF16 model. For tool-enabled evaluation, follow the [evaluation guide](eval/README.md). Training requires separately prepared annotations and videos.

## Training

AdaVDR starts from **Qwen3.5-9B**. [Supervised fine-tuning](#supervised-fine-tuning) teaches the model to choose tools and reflect on their results. [NASA-GRPO](#reinforcement-learning-with-nasa-grpo) then trains the policy to find evidence and avoid unnecessary tool calls. You can start directly with RL using the published SFT checkpoint.

Run the commands from the repository root. Use separate Python 3.11 environments for SFT and RL. Replace the example paths under `/shared` with your own data and output paths. To preview either training command without launching a job, append `--dry-run` to its `train.sh` invocation.

### Supervised fine-tuning

The [SFT recipe](sft/configs/adavdr_9b.sh) uses rank-8 LoRA for five epochs on one node with eight GPUs. We trained on 2,844 verified trajectories. Prepare [multimodal JSONL and videos](sft/README.md#training-data) and install [the matching PyTorch and CUDA stack](sft/README.md#environment).

```bash
bash scripts/prepare_framework.sh sft
python -m pip install -r sft/requirements.txt
python -m pip install --no-build-isolation flash-attn==2.8.3
python -m pip install --no-deps -e ./sft/ms-swift

DATASET_PATHS=/shared/data/sft.jsonl \
OUTPUT_DIR=/shared/runs/adavdr-sft \
bash sft/scripts/train.sh
```

After training, set `ADAPTER_DIR` to the final checkpoint directory containing `adapter_config.json`. Merge it into a new `sft/ckpt` directory, which the RL launcher reads by default.

```bash
bash sft/scripts/merge_lora.sh "$ADAPTER_DIR" "$PWD/sft/ckpt"
```

### Reinforcement learning with NASA-GRPO

We used 928 annotated questions and sampled eight responses per question on two eight-GPU nodes. In the [RL environment](rl/README.md#environment), prepare the patched Megatron-LM framework and the Python dependencies. The repository includes the [Slime training runtime](rl/slime/) and [AdaVDR algorithm code](rl/adavdr/).

```bash
bash scripts/prepare_framework.sh rl
python -m pip install -r rl/requirements.txt
```

**Starting from the published SFT model?** Run this command only if you skipped the SFT stage.

```bash
hf download Accio-Lab/AdaVDR-SFT-9B --local-dir sft/ckpt
```

Prepare [the RL annotations](rl/README.md#data-and-preprocessing), including evidence clues and necessity probes. Start Ray, copy [`rl/.env.example`](rl/.env.example) to `rl/.env`, and [configure the judge, retrieval services and storage](rl/README.md#services-and-training). Use paths accessible from every worker. Image search sends selected video crops to external services, so use data approved for that purpose.

```bash
source rl/.env
export SLIME_TRAIN_DATA=/shared/data/rl.jsonl
export RUN_DIR=/shared/runs/adavdr-rl
bash rl/scripts/preprocess.sh
SLIME_NUM_ROLLOUTS=40 bash rl/scripts/train.sh
```

The example runs rollouts 0–39, ending at the step used for the released RL checkpoint. The default training limit is 1,000 rollouts. After the Ray job finishes, [export the native checkpoint](rl/README.md#initialization-resume-and-export) to a new Hugging Face model directory.

```bash
bash rl/scripts/export_hf.sh "$RUN_DIR/checkpoints" 39 /shared/models/AdaVDR-RL-9B
```

### How NASA-GRPO assigns credit

The [rollout loop](rl/adavdr/rollout/generate.py) tracks the evidence acquired at each turn. The following components determine which actions receive credit.

- **Outcome reward** — Evaluates final-answer correctness and penalizes invalid rollouts or those reaching the turn limit.
- **[Segment-guided evidence reward](rl/adavdr/rewards/evidence.py)** — Credits correct target entities and external facts needed to answer the question. Previously obtained clues are not credited again.
- **[Model-conditioned necessity weighting](rl/adavdr/necessity/necessary.py)** — Tests whether the current policy can recover the same information without a tool and reduces credit for bypassable calls. The policy snapshot is refreshed at each RL iteration.
- **[Tool-type reward normalization](rl/adavdr/rewards/normalize.py)** — Normalizes process rewards within each tool type to balance tools with different positive-reward rates, then scales the process signal to match the outcome advantage.
- **[Tool-level credit assignment](rl/adavdr/advantage/nasa_grpo.py)** — Applies outcome feedback to all generated tokens and local process credit only to tokens of the credited tool action.

<div align="center">
  <img src="assets/nasa_grpo.png" alt="NASA-GRPO training framework" width="100%">
</div>

# Results

We evaluate AdaVDR under the agentic setting on **VDR-EE** and **VideoDR**, using GPT-5.4 as the semantic answer judge. Improvements below are absolute percentage points over Qwen3.5-9B.

| Model | VDR-EE Entity | VDR-EE Event | VDR-EE Overall | VideoDR Overall |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 42.48 | 36.08 | 40.00 | 37.00 |
| AdaVDR-9B-SFT | 47.06 | 49.48 | 48.00 | 52.00 |
| SFT improvement | +4.58 | +13.40 | +8.00 | +15.00 |
| **AdaVDR-9B** | **50.33** | **62.89** | **55.20** | **66.00** |
| **Final improvement** | **+7.85** | **+26.81** | **+15.20** | **+29.00** |

NASA-GRPO adds **14.00 points on VideoDR** and **7.20 points on VDR-EE** over the SFT model. The complete main-results figure includes baseline comparisons and question-type breakdowns.

<div align="center">
  <img src="assets/main_results.png" alt="Updated main benchmark results, including AdaVDR-9B-SFT and AdaVDR-9B" width="100%">
</div>

## Qualitative Cases

<div align="center">
  <img src="assets/cases.png" alt="Qualitative examples of AdaVDR" width="100%">
</div>

The entity-centric example shows AdaVDR skipping redundant temporal grounding when the relevant timestamp can be selected directly. In the event-centric example, AdaVDR detects an unreliable image-search result, refines the temporal evidence, and performs a new retrieval path to identify and verify the event. These cases illustrate how adaptive tool invocation reduces unnecessary steps while reflection helps recover from unreliable intermediate evidence.

# Citation

If you find AdaVDR useful in your research, please consider citing our paper.

```bibtex
@article{zhang2026adavdr,
  title   = {AdaVDR: Adaptive Tool Use and Reflection for Video Deep Research},
  author  = {Zhang, Xintong and Fan, Xiaomeng and Yan, Shilin and He, Ekko and Liu, Zicheng and Zou, Zijian and Zhang, Guannan and Wu, Yuwei and Gao, Zhi and Xue, Hongwei},
  journal = {arXiv preprint arXiv:2608.25559},
  year    = {2026}
}
```
