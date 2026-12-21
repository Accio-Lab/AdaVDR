import dataclasses
import logging
from argparse import Namespace
from collections.abc import Callable, Sequence

import torch
import torch.distributed as dist
from megatron.core import mpu
from tqdm import tqdm

from slime.utils import accelerator
from slime.utils.distributed_utils import get_gloo_group
from slime.utils.types import ParamInfo

from ..megatron_to_hf import convert_to_hf
from ..sglang import monkey_patch_torch_reductions
from ..hf_to_megatron.common import SafetensorReader
from .common import all_gather_params_async, named_params_and_buffers


class HfWeightIteratorDirect:
    def __init__(self, args, model, model_name, quantization_config, transform_ue8m0=True):
        self.args = args
        self.model = model
        self.model_name = model_name
        self.quantization_config = quantization_config
        self.transform_ue8m0 = transform_ue8m0
        self.megatron_local_param_info_buckets = _get_megatron_local_param_info_buckets(self.args, self.model)
        self._exp9_verify_reader = None
        self._exp9_verify_failures = 0
        if getattr(args, "exp9_verify_hf_export", False) and dist.get_rank() == 0:
            self._exp9_verify_reader = SafetensorReader(args.hf_checkpoint)

    def get_hf_weight_chunks(
        self,
        megatron_local_weights,
        progress_desc: str = "Update weights",
        should_convert_chunk: Callable[[int], bool] | None = None,
        param_info_buckets: Sequence[Sequence[ParamInfo]] | None = None,
    ):
        rank = dist.get_rank()
        param_info_buckets = (
            self.megatron_local_param_info_buckets if param_info_buckets is None else param_info_buckets
        )

        for chunk_idx, megatron_local_param_infos in enumerate(
            tqdm(param_info_buckets, disable=rank != 0, desc=progress_desc)
        ):
            megatron_full_params = _get_megatron_full_params(megatron_local_param_infos, megatron_local_weights)
            if should_convert_chunk is None or should_convert_chunk(chunk_idx):
                hf_named_tensors = self._convert_to_hf_named_tensors(megatron_full_params, megatron_local_param_infos)
            else:
                hf_named_tensors = []
            try:
                yield hf_named_tensors
            finally:
                del hf_named_tensors, megatron_full_params

    def _convert_to_hf_named_tensors(
        self,
        megatron_full_params: Sequence[torch.Tensor],
        param_infos: Sequence[ParamInfo],
    ):
        hf_named_tensors = []
        for info, param in zip(param_infos, megatron_full_params, strict=False):
            converted = convert_to_hf(
                    self.args,
                    self.model_name,
                    info.name,
                    param,
                    self.quantization_config,
                    transform_ue8m0=self.transform_ue8m0,
                )
            if self._exp9_verify_reader is not None:
                for hf_name, actual in converted:
                    if hf_name not in self._exp9_verify_reader:
                        logging.error("EXP9_EXPORT_VERIFY missing checkpoint tensor: %s <- %s", hf_name, info.name)
                        self._exp9_verify_failures += 1
                        continue
                    expected = self._exp9_verify_reader.get_tensor(hf_name)
                    if tuple(actual.shape) != tuple(expected.shape):
                        logging.error(
                            "EXP9_EXPORT_VERIFY shape mismatch: %s <- %s expected=%s actual=%s",
                            hf_name, info.name, tuple(expected.shape), tuple(actual.shape),
                        )
                        self._exp9_verify_failures += 1
                        continue
                    # Compare deterministic slices, avoiding a second full copy of
                    # multi-GB embedding/lm_head tensors during colocated startup.
                    actual_flat = actual.detach().reshape(-1)
                    expected_flat = expected.reshape(-1)
                    size = actual_flat.numel()
                    indices = torch.linspace(0, size - 1, steps=min(4096, size), device=actual.device).long()
                    actual_sample = actual_flat[indices].float().cpu()
                    expected_sample = expected_flat[indices.cpu()].float()
                    max_error = float((actual_sample - expected_sample).abs().max())
                    if max_error != 0.0:
                        logging.error(
                            "EXP9_EXPORT_VERIFY value mismatch: %s <- %s max_sample_error=%g",
                            hf_name, info.name, max_error,
                        )
                        self._exp9_verify_failures += 1
                    else:
                        logging.info("EXP9_EXPORT_VERIFY ok: %s <- %s", hf_name, info.name)
            hf_named_tensors.extend(converted)
        return hf_named_tensors


def _get_megatron_full_params(
    megatron_local_param_infos: Sequence[ParamInfo],
    megatron_local_weights,
) -> Sequence[torch.Tensor]:
    monkey_patch_torch_reductions()
    pp_size = mpu.get_pipeline_model_parallel_world_size()
    ep_size = mpu.get_expert_model_parallel_world_size()
    rank = dist.get_rank()
    # init params:
    params = []
    for info in megatron_local_param_infos:
        if dist.get_rank() == info.src_rank:
            params.append(
                torch.nn.Parameter(
                    megatron_local_weights[info.name].to(device=accelerator.current_device(), non_blocking=True),
                    requires_grad=False,
                )
            )
        else:
            params.append(torch.empty(info.shape, dtype=info.dtype, device=accelerator.current_device()))
    accelerator.synchronize()

    # broadcast params across pp ranks
    if pp_size > 1:
        handles = []
        for info, param in zip(megatron_local_param_infos, params, strict=False):
            if info.src_rank in dist.get_process_group_ranks(mpu.get_pipeline_model_parallel_group()):
                handles.append(
                    torch.distributed.broadcast(
                        param, src=info.src_rank, group=mpu.get_pipeline_model_parallel_group(), async_op=True
                    )
                )
        for handle in handles:
            handle.wait()

    # broadcast params across ep ranks
    if ep_size > 1:
        handles = []
        for info, param in zip(megatron_local_param_infos, params, strict=False):
            if ".experts." in info.name:
                src_rank = (
                    info.src_rank
                    if info.src_rank in dist.get_process_group_ranks(mpu.get_expert_model_parallel_group())
                    else rank
                )
                handles.append(
                    torch.distributed.broadcast(
                        param, src=src_rank, group=mpu.get_expert_model_parallel_group(), async_op=True
                    )
                )
        for handle in handles:
            handle.wait()

    # Set tp attrs for all params
    for info, param in zip(megatron_local_param_infos, params, strict=False):
        for key, value in info.attrs.items():
            setattr(param, key, value)

    # Batch async all_gather for all parameters
    gathered_params = all_gather_params_async(list(zip(megatron_local_param_infos, params, strict=False)))

    return gathered_params


def _get_megatron_local_param_info_buckets(args: Namespace, model: Sequence[torch.nn.Module]) -> list[list[ParamInfo]]:
    """
    Partition params into buckets ≤ update_weight_buffer_size (with TP replication).
    """
    param_infos = _get_megatron_local_param_infos(args, model)
    return pack_param_info_buckets(param_infos, args.update_weight_buffer_size)


def pack_param_info_buckets(
    param_infos: Sequence[ParamInfo],
    update_weight_buffer_size: int,
) -> list[list[ParamInfo]]:
    param_info_buckets = [[]]  # Start with one empty bucket
    buffer_size = 0  # Track current bucket size in bytes

    for info in param_infos:
        # Expert params use expert-TP size, others use regular-TP size
        if ".experts." in info.name:
            tp_size = mpu.get_expert_tensor_parallel_world_size()
        else:
            tp_size = mpu.get_tensor_model_parallel_world_size()

        # Full param size = shard size × TP replicas (all-gather will reconstruct full param)
        param_size = info.size * tp_size

        # If adding this param exceeds limit AND current bucket has params: start new bucket
        if buffer_size + param_size > update_weight_buffer_size and len(param_info_buckets[-1]) > 0:
            param_info_buckets.append([])
            buffer_size = 0

        # Add param to current bucket and update size
        param_info_buckets[-1].append(info)
        buffer_size += param_size

    return param_info_buckets


def _get_megatron_local_param_infos(args: Namespace, model: Sequence[torch.nn.Module]) -> list[ParamInfo]:
    """
    Build global param metadata: collect → exchange PP/EP → resolve duplicates (MTP virtual PP)
    by min src_rank → validate. Returns sorted ParamInfo identical across all ranks.
    """
    pp_size = mpu.get_pipeline_model_parallel_world_size()
    ep_size = mpu.get_expert_model_parallel_world_size()

    param_infos = {}
    rank = dist.get_rank()
    for name, param in named_params_and_buffers(args, model):
        param_infos[name] = ParamInfo(
            name=name,
            dtype=param.dtype,
            shape=param.shape,
            attrs={
                "tensor_model_parallel": getattr(param, "tensor_model_parallel", False),
                "partition_dim": getattr(param, "partition_dim", -1),
                "partition_stride": getattr(param, "partition_stride", 1),
                "parallel_mode": getattr(param, "parallel_mode", None),
            },
            size=param.numel() * param.element_size(),
            src_rank=rank,
        )

    if pp_size > 1:
        param_infos_list = [None] * pp_size
        dist.all_gather_object(
            obj=(rank, param_infos), object_list=param_infos_list, group=mpu.get_pipeline_model_parallel_group()
        )
        for src_rank, infos in param_infos_list:
            if src_rank == rank:
                continue
            for name, info in infos.items():
                if name in param_infos:
                    old_info = param_infos[name]
                    if old_info.src_rank > src_rank:
                        param_infos[name] = info
                else:
                    param_infos[name] = info

    if ep_size > 1:
        param_infos_list = [None] * ep_size
        dist.all_gather_object(
            obj=(rank, param_infos), object_list=param_infos_list, group=mpu.get_expert_model_parallel_group()
        )
        for src_rank, infos in param_infos_list:
            for name, info in infos.items():
                if name not in param_infos:
                    # here we need to set the src_rank to the rank within the expert model parallel group
                    info = dataclasses.replace(info, src_rank=src_rank)
                    param_infos[name] = info

    param_infos = list(param_infos.values())
    param_infos = sorted(param_infos, key=lambda info: info.name)

    # Check all ranks has the same parameter info
    all_param_info_list = [None] * dist.get_world_size()
    dist.all_gather_object(
        obj=param_infos,
        object_list=all_param_info_list,
        group=get_gloo_group(),
    )
    for i, param_info in enumerate(param_infos):
        for infos in all_param_info_list:
            assert infos[i].name == param_info.name, f"Parameter name mismatch: {infos[i].name} != {param_info.name}"
            assert (
                infos[i].shape == param_info.shape
            ), f"Parameter shape mismatch: {infos[i].shape} != {param_info.shape}"
            assert (
                infos[i].dtype == param_info.dtype
            ), f"Parameter dtype mismatch: {infos[i].dtype} != {param_info.dtype}"

    return param_infos
