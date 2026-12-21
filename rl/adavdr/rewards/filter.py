"""Reject reward-invalid NASA-GRPO groups so Slime resamples them."""

import os

_consecutive_video_failures = 0

from slime.rollout.filter_hub.base_types import DynamicFilterOutput
from slime.rollout.filter_hub.dynamic_sampling_filters import check_reward_nonzero_std_with_fallback


def check_nasa_grpo_group(args, samples, **kwargs):
    global _consecutive_video_failures
    if any((sample.metadata or {}).get("video_decode_invalid") for sample in samples):
        _consecutive_video_failures += 1
        if _consecutive_video_failures >= int(os.environ.get("VIDEO_DECODE_MAX_FAILED_GROUPS", "16")):
            raise RuntimeError("16 consecutive video decode groups failed; stopping instead of resampling forever")
        return DynamicFilterOutput(keep=False, reason="video_decode_invalid", keep_when_insufficient=False)
    _consecutive_video_failures = 0
    invalid = [sample for sample in samples if (sample.metadata or {}).get("reward_invalid")]
    if invalid:
        return DynamicFilterOutput(keep=False, reason="nasa_grpo_reward_invalid", keep_when_insufficient=False)
    return check_reward_nonzero_std_with_fallback(args, samples, **kwargs)
