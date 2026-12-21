import logging
import os
import pickle
import re
from contextlib import contextmanager
from pathlib import Path

import torch

# TODO: may need to copy those 2 functions and do refactoring.
from megatron.training.checkpointing import load_checkpoint as _load_checkpoint_megatron
from megatron.training.checkpointing import save_checkpoint
from megatron.training.global_vars import get_args
from slime.utils.distributed_utils import get_gloo_group

try:
    # Here we patch out the `validate_non_overlapping_shards_metadata` in both functions
    # because it is really slow for large models with many shards.
    # TODO: find a less hacky way to do this.
    import torch.distributed as dist
    import torch.distributed._shard.sharding_spec as shard_spec
    from torch.distributed._shard.sharded_tensor import ShardedTensor
    from torch.distributed._shard.sharded_tensor.metadata import ShardedTensorMetadata
    from torch.distributed._shard.sharded_tensor.shard import Shard
    from torch.distributed._shard.sharded_tensor.utils import _parse_and_validate_remote_device
    from torch.distributed._shard.sharding_spec.api import EnumerableShardingSpec

    def __post_init__(self):
        pass

    EnumerableShardingSpec.__post_init__ = __post_init__

    @classmethod
    def _init_from_local_shards_and_global_metadata(  # type: ignore[override]
        cls,
        local_shards: list[Shard],
        sharded_tensor_metadata: ShardedTensorMetadata,
        process_group=None,
        init_rrefs=False,
        sharding_spec=None,
    ) -> ShardedTensor:
        """
        Initialize a ShardedTensor with local shards and a global
        ShardedTensorMetadata built on each rank.

        Warning: This API is experimental and subject to change. It does
                 not do cross rank validations, and fully rely on the user
                 for the correctness of sharded_tensor_metadata on each rank
        """
        process_group = cls._normalize_pg(process_group)
        current_rank = dist.get_rank()  # intentional to get global rank

        shards_metadata = sharded_tensor_metadata.shards_metadata

        local_shard_metadatas = []

        # collect local shard metadatas from the global sharded_tensor_metadata
        for shard_metadata in shards_metadata:  # type: ignore[attr-defined]
            rank, local_device = _parse_and_validate_remote_device(process_group, shard_metadata.placement)

            if current_rank == rank:
                local_shard_metadatas.append(shard_metadata)

        shards_metadata = sharded_tensor_metadata.shards_metadata
        tensor_properties = sharded_tensor_metadata.tensor_properties

        if sharding_spec is None:
            spec = shard_spec._infer_sharding_spec_from_shards_metadata(shards_metadata)
        else:
            spec = sharding_spec

        sharded_tensor = ShardedTensor.__new__(
            ShardedTensor,
            spec,
            sharded_tensor_metadata.size,
            dtype=tensor_properties.dtype,
            layout=tensor_properties.layout,
            pin_memory=tensor_properties.pin_memory,
            requires_grad=tensor_properties.requires_grad,
        )

        # done validation, add local_shards
        sharded_tensor._local_shards = local_shards
        sharded_tensor._prepare_init(process_group=process_group, init_rrefs=init_rrefs)

        # run post initialization, i.e. map registration, rpc initialization
        sharded_tensor._post_init()
        return sharded_tensor

    ShardedTensor._init_from_local_shards_and_global_metadata = _init_from_local_shards_and_global_metadata

except ImportError:
    pass

logger = logging.getLogger(__name__)


@contextmanager
def _route_checkpoint_object_collectives_to_gloo():
    """Use the all-ranks CPU group for unscoped checkpoint metadata exchange."""
    original_all_gather_object = torch.distributed.all_gather_object
    original_gather_object = torch.distributed.gather_object
    original_scatter_object_list = torch.distributed.scatter_object_list
    original_barrier = torch.distributed.barrier

    def all_gather_object_gloo(object_list, obj, group=None, *args, **kwargs):
        # Only reroute an unscoped/global metadata exchange.  TP/DP subgroups
        # must retain their own membership and collective ordering.
        use_world_gloo = group is None or group is torch.distributed.group.WORLD
        if not use_world_gloo:
            return original_all_gather_object(
                object_list,
                obj,
                group=group,
                *args,
                **kwargs,
            )

        # PyTorch's all_gather_object asks the process group for its default
        # device.  With Slime's reloadable WORLD wrapper that can incorrectly
        # resolve to CUDA even when the selected group is Gloo.  Serialize and
        # gather explicitly on CPU so checkpoint metadata never touches NCCL.
        selected_group = get_gloo_group()
        payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        payload_tensor = torch.frombuffer(bytearray(payload), dtype=torch.uint8).clone()
        size_tensor = torch.tensor([payload_tensor.numel()], dtype=torch.long, device="cpu")
        world_size = torch.distributed.get_world_size(selected_group)
        gathered_sizes = [torch.zeros(1, dtype=torch.long, device="cpu") for _ in range(world_size)]
        torch.distributed.all_gather(gathered_sizes, size_tensor, group=selected_group)

        max_size = max(int(size.item()) for size in gathered_sizes)
        if payload_tensor.numel() < max_size:
            padded = torch.zeros(max_size, dtype=torch.uint8, device="cpu")
            padded[: payload_tensor.numel()] = payload_tensor
            payload_tensor = padded
        gathered_payloads = [torch.empty(max_size, dtype=torch.uint8, device="cpu") for _ in range(world_size)]
        torch.distributed.all_gather(gathered_payloads, payload_tensor, group=selected_group)
        for index, (tensor, size) in enumerate(zip(gathered_payloads, gathered_sizes, strict=True)):
            object_list[index] = pickle.loads(tensor[: int(size.item())].numpy().tobytes())

    def gather_object_gloo(obj, object_gather_list=None, dst=0, group=None, group_dst=None):
        use_world_gloo = group is None or group is torch.distributed.group.WORLD
        if not use_world_gloo or group_dst is not None:
            return original_gather_object(
                obj,
                object_gather_list=object_gather_list,
                dst=dst,
                group=group,
                group_dst=group_dst,
            )

        # DCP uses gather_object only for small global metadata.  Reuse the
        # explicit CPU/Gloo all-gather implementation and retain gather's
        # destination-only output semantics.
        gathered = [None] * torch.distributed.get_world_size(get_gloo_group())
        all_gather_object_gloo(gathered, obj, group=None)
        if torch.distributed.get_rank() == dst:
            if object_gather_list is None:
                raise ValueError("object_gather_list must be provided on the destination rank")
            object_gather_list[:] = gathered

    def scatter_object_list_gloo(
        scatter_object_output_list,
        scatter_object_input_list=None,
        src=0,
        group=None,
        group_src=None,
    ):
        use_world_gloo = group is None or group is torch.distributed.group.WORLD
        if not use_world_gloo or group_src is not None:
            return original_scatter_object_list(
                scatter_object_output_list,
                scatter_object_input_list=scatter_object_input_list,
                src=src,
                group=group,
                group_src=group_src,
            )

        # DCP scatters one small load plan per global rank.  Broadcast the
        # source's complete plan list through the explicit CPU/Gloo path, then
        # select the local entry; this preserves scatter semantics.
        source_payloads = [None] * torch.distributed.get_world_size(get_gloo_group())
        local_payload = scatter_object_input_list if torch.distributed.get_rank() == src else None
        all_gather_object_gloo(source_payloads, local_payload, group=None)
        source_list = source_payloads[src]
        if source_list is None:
            raise RuntimeError(f"missing scatter payload from global source rank {src}")
        scatter_object_output_list[0] = source_list[torch.distributed.get_rank()]

    def barrier_gloo(group=None, async_op=False, device_ids=None):
        use_world_gloo = group is None or group is torch.distributed.group.WORLD
        if use_world_gloo:
            return original_barrier(group=get_gloo_group(), async_op=async_op)
        return original_barrier(
            group=group,
            async_op=async_op,
            device_ids=device_ids,
        )

    torch.distributed.all_gather_object = all_gather_object_gloo
    torch.distributed.gather_object = gather_object_gloo
    torch.distributed.scatter_object_list = scatter_object_list_gloo
    torch.distributed.barrier = barrier_gloo
    try:
        yield
    finally:
        torch.distributed.all_gather_object = original_all_gather_object
        torch.distributed.gather_object = original_gather_object
        torch.distributed.scatter_object_list = original_scatter_object_list
        torch.distributed.barrier = original_barrier

__all__ = ["save_checkpoint"]


def load_checkpoint(ddp_model, optimizer, opt_param_scheduler, checkpointing_context):
    # ref: how megatron `load_checkpoint` gets directory
    args = get_args()
    load_path = args.load

    assert Path(load_path).exists() and _is_dir_nonempty(
        load_path
    ), f"{args.load=} does not exist or is an empty directory. Did you specify the wrong folder?"

    if _is_megatron_checkpoint(load_path):
        # Megatron's tracker-file reader checks the maximum iteration using a
        # CUDA all_reduce on the default NCCL WORLD.  That communicator is
        # reloadable under Slime and can stall across nodes before any shards
        # are read.  The value is CPU metadata, so perform the same check on
        # Slime's all-ranks Gloo group.
        import megatron.training.checkpointing as megatron_checkpointing

        original_read_metadata = megatron_checkpointing.read_metadata

        def read_metadata_gloo(tracker_filename):
            metastring = Path(tracker_filename).read_text().strip()
            release = False
            try:
                iteration = int(metastring)
            except ValueError:
                release = metastring == "release"
                if not release:
                    raise RuntimeError(f"Invalid checkpoint metadata: {tracker_filename}")
                iteration = 0

            if torch.distributed.is_initialized():
                iteration_tensor = torch.tensor([iteration], dtype=torch.long, device="cpu")
                torch.distributed.all_reduce(
                    iteration_tensor,
                    op=torch.distributed.ReduceOp.MAX,
                    group=get_gloo_group(),
                )
                iteration = int(iteration_tensor.item())
            logger.info("checkpoint tracker metadata resolved via Gloo: iteration=%s", iteration)
            return iteration, release

        megatron_checkpointing.read_metadata = read_metadata_gloo
        try:
            with _route_checkpoint_object_collectives_to_gloo():
                return _load_checkpoint_megatron(
                    ddp_model=ddp_model,
                    optimizer=optimizer,
                    opt_param_scheduler=opt_param_scheduler,
                    checkpointing_context=checkpointing_context,
                    skip_load_to_model_and_opt=False,
                )
        finally:
            megatron_checkpointing.read_metadata = original_read_metadata
    else:
        return _load_checkpoint_hf(
            ddp_model=ddp_model,
            optimizer=optimizer,
            args=args,
            load_path=load_path,
        )


def _is_megatron_checkpoint(path: str | Path) -> bool:
    return (Path(path) / "latest_checkpointed_iteration.txt").is_file() or bool(
        re.fullmatch(r"iter_\d{7}", Path(path).name)
    )


def _load_checkpoint_hf(ddp_model, optimizer, args, load_path: str):
    logger.info(f"Load checkpoint from HuggingFace model into Megatron (path={load_path})")
    from slime.backends.megatron_utils.hf_to_megatron import load_hf_weights

    load_hf_weights(args, ddp_model, load_path)

    # Copied from Megatron-core :: load_checkpoint (with simplifications)
    if (args.fp16 or args.bf16) and optimizer is not None:
        assert not args.load_main_params_from_ckpt
        optimizer.reload_model_params()

    # We can see `successfully loaded checkpoint from ... [ t 1/2, p 1/1 ] at iteration 0`
    # when loading Megatron, thus it is 0
    iteration = 0
    num_floating_point_operations_so_far = 0
    return iteration, num_floating_point_operations_so_far


def _is_dir_nonempty(path):
    with os.scandir(path) as it:
        return any(it)
