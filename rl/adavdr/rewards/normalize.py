"""Normalize NASA-GRPO channels before samples are sharded over DP ranks.

Outcome rewards use the usual per-prompt (GRPO group) z-score. Process
rewards are different: events from different tools are not interchangeable,
so each tool type is RMS-scaled across the complete rollout batch without
centering. This preserves the sign of a successful process event.
"""

from __future__ import annotations

import torch


_MIN_TOOL_EVENTS_FOR_RMS = 4
_EPS = 1e-6


def _group_normalize(values: list[float], groups: list[int]) -> list[float]:
    tensor = torch.tensor(values, dtype=torch.float32)
    output = torch.zeros_like(tensor)
    for group in sorted(set(groups)):
        indices = [i for i, value in enumerate(groups) if value == group]
        x = tensor[indices]
        centered = x - x.mean()
        std = torch.sqrt((centered * centered).mean())
        output[indices] = centered / (std + _EPS) if len(indices) > 1 else centered
    return output.tolist()


def _tool_type_rms_normalize(
    values: list[float],
    tool_types: list[str],
    *,
    min_events: int = _MIN_TOOL_EVENTS_FOR_RMS,
) -> tuple[list[float], dict[str, dict[str, float | int | bool]]]:
    """RMS-scale process events independently by tool type.

    Sparse tool types retain their raw scores. Unlike a z-score, RMS scaling
    does not subtract a mean, so positive evidence cannot become a negative
    training signal merely because another event received a larger score.
    """
    if len(values) != len(tool_types):
        raise RuntimeError("NASA-GRPO process scores and tool types are misaligned")
    if not values:
        return [], {}

    tensor = torch.tensor(values, dtype=torch.float32)
    if not torch.isfinite(tensor).all():
        raise RuntimeError("NASA-GRPO process scores contain NaN or infinity")

    output = tensor.clone()
    diagnostics: dict[str, dict[str, float | int | bool]] = {}
    for tool_type in sorted(set(tool_types)):
        indices = [i for i, value in enumerate(tool_types) if value == tool_type]
        x = tensor[indices]
        rms = torch.sqrt(torch.mean(x * x))
        applied = len(indices) >= min_events and float(rms) > _EPS
        if applied:
            output[indices] = x / (rms + _EPS)
        diagnostics[tool_type] = {
            "event_count": len(indices),
            "rms": float(rms),
            "rms_applied": applied,
        }
    return output.tolist(), diagnostics


def post_process(args, samples):
    if not samples or any(sample.train_metadata is None for sample in samples):
        raise RuntimeError("NASA-GRPO reward post-process received samples without train_metadata")
    groups = [int(sample.group_index) for sample in samples]
    outcomes = [float(sample.train_metadata["outcome_reward"]) for sample in samples]
    normalized_outcomes = _group_normalize(outcomes, groups)

    event_values, event_types, event_locations = [], [], []
    for sample_index, sample in enumerate(samples):
        scores = sample.train_metadata["turn_scores"]
        mask = sample.train_metadata.get("turn_reward_mask")
        tool_types = sample.train_metadata.get("turn_tool_types")
        necessities = sample.train_metadata.get("turn_necessity")
        necessity_weights = sample.train_metadata.get("turn_necessity_weight")
        clue_ids = sample.train_metadata.get("turn_clue_ids")
        arrays = (scores, mask, tool_types, necessities, necessity_weights, clue_ids)
        if any(value is None for value in arrays) or len({len(value) for value in arrays}) != 1:
            raise RuntimeError(
                "AdaVDR turn metadata arrays are missing or misaligned"
            )
        for turn_index, (score, enabled, tool_type) in enumerate(
            zip(scores, mask, tool_types, strict=True)
        ):
            if not enabled:
                continue
            event_values.append(float(score))
            event_types.append(str(tool_type))
            event_locations.append((sample_index, turn_index))
    normalized_events, process_diagnostics = _tool_type_rms_normalize(event_values, event_types)
    normalized_turns = [[0.0] * len(sample.train_metadata["turn_scores"]) for sample in samples]
    for (sample_index, turn_index), value in zip(event_locations, normalized_events, strict=True):
        normalized_turns[sample_index][turn_index] = value

    outcome_abs = max(sum(abs(x) for x in normalized_outcomes) / max(len(normalized_outcomes), 1), 0.3)
    turn_abs = sum(abs(x) for x in normalized_events) / max(len(normalized_events), 1)
    turn_scale = min(outcome_abs / (turn_abs + _EPS), 10.0) if normalized_events else 1.0
    for index, sample in enumerate(samples):
        sample.train_metadata["normalized_outcome_reward"] = normalized_outcomes[index]
        sample.train_metadata["normalized_turn_scores"] = [x * turn_scale for x in normalized_turns[index]]
        sample.train_metadata["turn_scale"] = turn_scale
        sample.train_metadata["process_normalization"] = {
            "method": "batch_tool_type_rms",
            "centered": False,
            "min_events": _MIN_TOOL_EVENTS_FOR_RMS,
            "tools": process_diagnostics,
            "necessity_event_counts": {
                status: sum(
                    bool(enabled) and necessity == status
                    for necessity, enabled in zip(
                        sample.train_metadata["turn_necessity"],
                        sample.train_metadata["turn_reward_mask"], strict=True,
                    )
                )
                for status in ("necessary", "unnecessary", "skipped")
            },
        }

    # The scalar is retained only for standard Slime metrics. The custom
    # advantage consumes the two explicit normalized channels above.
    raw_rewards = outcomes
    return raw_rewards, raw_rewards
