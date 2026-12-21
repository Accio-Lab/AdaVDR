"""Human-readable, per-step rollout trajectory dumps for AdaVDR."""

import json
from pathlib import Path


def _json_default(value):
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if hasattr(value, "value"):
        return value.value
    return str(value)


def log_rollout_step(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    base = Path(args.save or "./adavdr_train") / "rollouts"
    base.mkdir(parents=True, exist_ok=True)
    destination = base / f"step_{rollout_id:06d}.jsonl"
    temporary = destination.with_suffix(".jsonl.tmp")

    with temporary.open("w", encoding="utf-8") as stream:
        for position, sample in enumerate(samples):
            metadata = dict(sample.metadata or {})
            record = {
                "outer_step": rollout_id,
                "position": position,
                "group_index": sample.group_index,
                "sample_index": sample.index,
                "rollout_id": sample.rollout_id,
                "status": getattr(sample.status, "value", sample.status),
                "prompt": sample.prompt,
                "response": sample.response,
                "response_length": sample.response_length,
                "label": sample.label,
                "reward": sample.reward,
                "trajectory": metadata.get("trajectory") or metadata.get("conversation"),
                "question": metadata.get("question"),
                "sample_id": metadata.get("sample_id"),
                "video_path": metadata.get("video_path"),
                "tool_calls": metadata.get("tool_calls"),
                "metadata": metadata,
                "rollout_time_seconds": rollout_time,
                "rollout_extra_metrics": rollout_extra_metrics,
            }
            stream.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")
    temporary.replace(destination)
    return False
