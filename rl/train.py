import os

import ray

from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args
from slime.utils.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.utils.misc import should_run_periodic_action


def train(args):
    # Older Slime argument parsers do not expose the critic-only training mode.
    # Preserve the normal actor-training behavior used by this experiment.
    if not hasattr(args, "critic_train_only"):
        args.critic_train_only = False

    configure_logger()
    # allocate the GPUs
    pgs = create_placement_groups(args)
    init_tracking(args)

    # create the rollout manager, with sglang engines inside.
    # need to initialize rollout manager first to calculate num_rollout
    rollout_manager, num_rollout_per_epoch = create_rollout_manager(args, pgs["rollout"])

    # create the actor and critic models
    actor_model, critic_model = create_training_models(args, pgs, rollout_manager)

    export_hf_path = os.environ.get("SLIME_EXPORT_HF_ONLY")
    if export_hf_path:
        actor_model.export_hf(export_hf_path)
        ray.get(rollout_manager.dispose.remote())
        finish_tracking(args)
        return

    # Conversion-only mode: with --num-rollout 0 Megatron intentionally skips
    # optimizer construction.  Persist the freshly imported HF weights as a
    # native distributed checkpoint before any rollout weight synchronization.
    if os.environ.get("SLIME_SAVE_INITIAL_CHECKPOINT") == "1":
        if args.num_rollout != 0:
            raise ValueError("SLIME_SAVE_INITIAL_CHECKPOINT=1 requires --num-rollout 0")
        if args.save is None:
            raise ValueError("SLIME_SAVE_INITIAL_CHECKPOINT=1 requires --save")
        actor_model.save_model(0, force_sync=True)
        ray.get(rollout_manager.dispose.remote())
        finish_tracking(args)
        return

    # Cheap distributed startup diagnostic: model construction includes
    # optimizer creation and checkpoint loading.  Exit before publishing
    # weights or generating an expensive rollout once those have succeeded.
    if os.environ.get("SLIME_INIT_ONLY") == "1":
        ray.get(rollout_manager.dispose.remote())
        finish_tracking(args)
        return

    # Full disk sync owns the weights onload inside ActorGroup immediately
    # before update_weights_from_disk.  Onloading here as well resumes the
    # same SGLang `weights` tag twice and crashes its scheduler with KeyError.
    disk_weight_sync = args.update_weight_mode == "full" and args.update_weight_transport == "disk"
    if args.offload_rollout and not disk_weight_sync:
        ray.get(rollout_manager.onload_weights.remote())

    # always update weight first so that sglang has the loaded weights from training.
    # In rollout-only diagnostics SGLang already owns the original HF
    # checkpoint.  Do not invoke the (possibly disk-backed) Megatron weight
    # updater: there is no training model/export to publish in this mode.
    # SGLang is initially constructed directly from ``args.hf_checkpoint``.
    # When the Megatron checkpoint was converted offline from that exact HF
    # checkpoint, exporting Megatron back to HF before rollout 0 is redundant
    # and can be prohibitively expensive on a multi-node job.  This switch only
    # skips that initial publication; post-training publications below remain
    # unchanged so later rollouts still receive the updated actor weights.
    skip_initial_weight_update = os.environ.get("SLIME_SKIP_INITIAL_WEIGHT_UPDATE") == "1"
    if skip_initial_weight_update:
        print("SLIME_SKIP_INITIAL_WEIGHT_UPDATE=1: reuse the original HF checkpoint for rollout 0")
        # Full disk sync normally restores the rollout weights as a side effect
        # of ActorGroup.update_weights().  Since that call is intentionally
        # skipped here, explicitly resume the already-loaded HF weights before
        # restoring KV cache and issuing the first multimodal request.
        if args.offload_rollout and disk_weight_sync:
            ray.get(rollout_manager.onload_weights.remote())
    if not args.critic_train_only and not args.debug_rollout_only and not skip_initial_weight_update:
        actor_model.update_weights()

        if args.check_weight_update_equal:
            ray.get(rollout_manager.check_weights.remote(action="compare"))

    if args.offload_rollout:
        ray.get(rollout_manager.onload_kv.remote())

    # special case for eval-only
    if args.num_rollout == 0 and args.eval_interval is not None:
        ray.get(rollout_manager.eval.remote(rollout_id=0))

    def offload_train(rollout_id):
        if args.offload_train:
            # MegatronTrainRayActor.train() owns the wake_up/train/sleep
            # lifecycle when offload_train is enabled. Calling group.offload()
            # here pauses the same torch-memory-saver allocation twice and
            # crashes the workers after a successful step.
            return
        else:
            if args.critic_train_only:
                critic_model.clear_memory()
            else:
                actor_model.clear_memory()

    def save(rollout_id):
        if (not args.use_critic) or (rollout_id >= args.num_critic_only_steps and not args.critic_train_only):
            actor_model.save_model(
                rollout_id,
                force_sync=rollout_id == args.num_rollout - 1,
            )
        if args.use_critic:
            critic_model.save_model(
                rollout_id,
                force_sync=rollout_id == args.num_rollout - 1,
            )
        if args.rollout_global_dataset:
            ray.get(rollout_manager.save.remote(rollout_id))

    # train loop.
    # note that for async training, one can change the position of the sync operation(ray.get).
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        if args.eval_interval is not None and rollout_id == 0 and not args.skip_eval_before_train:
            ray.get(rollout_manager.eval.remote(rollout_id))

        rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))

        # Rollout-only runs are complete once generation (and its debug artifact
        # saving) finishes.  In particular, do not enter actor training or try
        # to synchronize a weight version that was never produced.
        if args.debug_rollout_only:
            continue

        if args.offload_rollout:
            ray.get(rollout_manager.offload.remote())

        if args.use_critic:
            critic_train_handle = critic_model.async_train(rollout_id, rollout_data_ref)
            if rollout_id >= args.num_critic_only_steps and not args.critic_train_only:
                ray.get(actor_model.async_train(rollout_id, rollout_data_ref))
            ray.get(critic_train_handle)
        else:
            ray.get(actor_model.async_train(rollout_id, rollout_data_ref))

        if should_run_periodic_action(rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout):
            save(rollout_id)

        offload_train(rollout_id)
        if args.offload_rollout and not disk_weight_sync:
            ray.get(rollout_manager.onload_weights.remote())
        if not args.critic_train_only:
            actor_model.update_weights()
        if args.offload_rollout:
            ray.get(rollout_manager.onload_kv.remote())

        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
            ray.get(rollout_manager.eval.remote(rollout_id))

    ray.get(rollout_manager.dispose.remote())
    finish_tracking(args)


if __name__ == "__main__":
    args = parse_args()
    train(args)
