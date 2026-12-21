"""Token-aligned, two-channel NASA-GRPO advantage for Slime."""

from __future__ import annotations

import os

import torch


def _normalize(values: torch.Tensor, group_ids: list[int], eps: float = 1e-6) -> torch.Tensor:
    result = torch.zeros_like(values)
    for group in sorted(set(group_ids)):
        indices = [i for i, item in enumerate(group_ids) if item == group]
        x = values[indices]
        centered = x - x.mean()
        std = torch.sqrt((centered * centered).mean())
        result[indices] = centered / (std + eps) if len(indices) > 1 else centered
    return result


def _normalize_turn_events(turn_scores: list[list[float]], group_ids: list[int], device) -> list[list[float]]:
    output = [[0.0] * len(scores) for scores in turn_scores]
    for group in sorted(set(group_ids)):
        events = [(sample, turn, score) for sample, gid in enumerate(group_ids) if gid == group
                  for turn, score in enumerate(turn_scores[sample])]
        if not events:
            continue
        values = torch.tensor([event[2] for event in events], dtype=torch.float32, device=device)
        centered = values - values.mean()
        std = torch.sqrt((centered * centered).mean())
        normalized = centered / (std + 1e-6) if len(events) > 1 else centered
        for event, value in zip(events, normalized.tolist(), strict=True):
            output[event[0]][event[1]] = value
    return output


def compute_nasa_grpo_advantages(args, rollout_data) -> None:
    from megatron.core import mpu

    if mpu.get_context_parallel_world_size() != 1:
        raise RuntimeError("NASA-GRPO advantage currently requires context_parallel_size=1")
    metadata = rollout_data.get("metadata")
    if not metadata or len(metadata) != len(rollout_data["response_lengths"]):
        raise RuntimeError("NASA-GRPO train metadata is missing or misaligned")
    device = rollout_data["kl"][0].device
    turn_scores = [[float(x) for x in item["turn_scores"]] for item in metadata]
    turn_masks = [[bool(x) for x in item.get("turn_reward_mask", [])] for item in metadata]
    required_turn_arrays = ("turn_reward_mask", "turn_boundaries", "turn_tool_types",
                            "turn_necessity", "turn_necessity_weight", "turn_clue_ids")
    for sample_index, (item, scores) in enumerate(zip(metadata, turn_scores, strict=True)):
        if any(key not in item or len(item[key]) != len(scores) for key in required_turn_arrays):
            raise RuntimeError(f"AdaVDR turn metadata arrays are missing or misaligned for sample {sample_index}")
    if any("normalized_outcome_reward" not in item or "normalized_turn_scores" not in item for item in metadata):
        raise RuntimeError("NASA-GRPO channels were not normalized before DP sharding")
    normalized_outcomes = [float(item["normalized_outcome_reward"]) for item in metadata]
    normalized_turns = [[float(x) for x in item["normalized_turn_scores"]] for item in metadata]
    process_gamma = float(os.environ.get(
        "NASA_GRPO_PROCESS_GAMMA", os.environ.get("NASA_GRPO_GAMMA", "0")
    ))
    outcome_weight = float(os.environ.get("NASA_GRPO_OUTCOME_WEIGHT", "1.0"))
    turn_weight = float(os.environ.get("NASA_GRPO_TURN_WEIGHT", "0.3"))

    advantages = []
    outcome_advantages = []
    process_advantages = []
    for index, (length, mask, meta, kl) in enumerate(zip(
        rollout_data["response_lengths"], rollout_data["loss_masks"], metadata, rollout_data["kl"], strict=True
    )):
        if len(mask) != length or len(kl) != length:
            raise RuntimeError(f"NASA-GRPO token alignment mismatch for sample {index}")
        boundaries = [int(x) for x in meta["turn_boundaries"]]
        if len(boundaries) != len(turn_scores[index]) or boundaries != sorted(boundaries):
            raise RuntimeError(f"NASA-GRPO turn boundary mismatch for sample {index}")
        # A trajectory that exhausts all bad-pattern retries is deliberately
        # retained for observability with an all-zero loss mask.  It has no
        # trainable assistant token by construction, so its stale turn
        # boundaries must not be treated as an alignment error.  Keep all
        # three advantage channels identically zero and let the normal masked
        # loss skip this completion without dropping the rest of the group.
        if not bool(mask.any()):
            zeros = torch.zeros_like(kl, dtype=torch.float32)
            advantages.append(zeros)
            outcome_advantages.append(zeros.clone())
            process_advantages.append(zeros.clone())
            continue
        if any(pos < 0 or pos >= length or not bool(mask[pos]) for pos in boundaries):
            raise RuntimeError(f"NASA-GRPO reward boundary is not an assistant token for sample {index}")
        process_signals = [turn_weight * x if enabled else 0.0
                           for x, enabled in zip(normalized_turns[index], turn_masks[index], strict=True)]
        process_returns = [0.0] * len(process_signals)
        running = 0.0
        for turn in range(len(process_signals) - 1, -1, -1):
            running = process_signals[turn] + process_gamma * running
            process_returns[turn] = running
        # Outcome is a sequence-level signal: every assistant decision that
        # contributed to the trajectory receives it without temporal decay.
        outcome_advantage = outcome_weight * normalized_outcomes[index]
        per_turn_return = [outcome_advantage + value for value in process_returns]
        advantage = torch.zeros_like(kl, dtype=torch.float32)
        outcome_component = torch.zeros_like(kl, dtype=torch.float32)
        process_component = torch.zeros_like(kl, dtype=torch.float32)
        start = 0
        for boundary, value, process_value in zip(
            boundaries, per_turn_return, process_returns, strict=True
        ):
            advantage[start:boundary + 1] = float(value) * mask[start:boundary + 1]
            outcome_component[start:boundary + 1] = float(outcome_advantage) * mask[start:boundary + 1]
            process_component[start:boundary + 1] = float(process_value) * mask[start:boundary + 1]
            start = boundary + 1
        advantage -= float(args.kl_coef) * kl.float()
        advantages.append(advantage)
        outcome_advantages.append(outcome_component)
        process_advantages.append(process_component)
    rollout_data["advantages"] = advantages
    rollout_data["returns"] = [item.clone() for item in advantages]
    # Diagnostic-only components. Their sum equals the reward part of the
    # training advantage; policy_loss_function logs them without using them
    # for backpropagation.
    rollout_data["nasa_grpo_outcome_advantages"] = outcome_advantages
    rollout_data["nasa_grpo_process_advantages"] = process_advantages
