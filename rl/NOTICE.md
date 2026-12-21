# Framework notes

The training runtime under [slime](slime/), [slime_plugins](slime_plugins/) and [train.py](train.py) is adapted from [Slime](https://github.com/THUDM/slime), version 0.3.1 in the training environment. Its [Apache 2.0 license](slime/LICENSE) accompanies this source snapshot. The snapshot preserves local changes for multimodal loading, policy weight transfer, necessity probes, and tracking the outcome and process components of NASA-GRPO. It contains the Qwen3.5-VL training path used by AdaVDR. The application code is under [adavdr](adavdr/).

[The Megatron-LM patch](patches/Megatron-LM.patch) modifies [NVIDIA Megatron-LM at 1dcf0da](https://github.com/NVIDIA/Megatron-LM/tree/1dcf0dafa884ad52ffb243625717a3471643e087) for the training runtime, including attention, parallelism, optimizer and checkpoint handling. The [upstream notices](patches/Megatron-LM.LICENSE) apply to the corresponding files. The preparation script preserves the source headers and license files.
