"""
Custom multi-turn rollout for Vision-DeepResearch tool-calling.

Usage: --custom-generate-function-path adavdr.rollout.generate.generate

Flow per sample:
    1. Model generates (assistant turn, loss_mask=1)
    2. Env processes: extract <tool_call> or <answer>
       - If <answer>: done, record final answer
       - If <tool_call>: execute tool, encode observation (loss_mask=0)
    3. Repeat until max_turns or model provides <answer>
    4. Finalize: decode response, merge multimodal inputs, prepare teacher GOLD signal, set status
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import logging
import re
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import aiohttp
import torch

from slime.utils.types import Sample
from adavdr.tools.safe_video import VideoDecodeError

__all__ = ["generate"]


def encode_image_for_rollout_engine(image):
    # Keep the tokenizer stack optional when testing the protocol on CPU.
    from slime.utils.processing_utils import encode_image_for_rollout_engine as encode
    return encode(image)


logger = logging.getLogger(__name__)

_SENSITIVE_FIELD_RE = re.compile(
    r"(?:api[_-]?key|authorization|cookie|password|secret|token|signature)", re.IGNORECASE
)
_SENSITIVE_TEXT_PATTERNS = (
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+"),
    re.compile(r"(?i)((?:api[_-]?key|authorization|cookie|password|secret|token|signature)\s*[:=]\s*)[^\s,;]+"),
    re.compile(r"\b(?:sk|ak)-[A-Za-z0-9_-]{12,}\b"),
)


def _redact_bad_pattern_debug(value: Any, *, max_chars: int = 4000) -> Any:
    """Return bounded diagnostic data with credentials removed."""
    if isinstance(value, dict):
        return {
            str(key): "<redacted>"
            if _SENSITIVE_FIELD_RE.search(str(key))
            else _redact_bad_pattern_debug(item, max_chars=max_chars)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact_bad_pattern_debug(item, max_chars=max_chars) for item in value]
    if not isinstance(value, str):
        return value
    redacted = value
    for pattern in _SENSITIVE_TEXT_PATTERNS:
        redacted = pattern.sub(lambda match: f"{match.group(1)}<redacted>" if match.lastindex else "<redacted>", redacted)
    if len(redacted) > max_chars:
        redacted = redacted[:max_chars] + "...<truncated>"
    return redacted

# Dummy messages for calculating trim length in chat template encoding
DUMMY_MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "I am a user."},
]


def _load_env_module(env_path: str | None):
    target = env_path or "adavdr.tools.env"
    module_path = Path(target)
    if module_path.suffix == ".py" and module_path.exists():
        spec = importlib.util.spec_from_file_location(f"env_{module_path.stem}", module_path)
        if spec and spec.loader:
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            return module
    return importlib.import_module(target)


def _build_env(env_module, sample: Sample, args: Any):
    build_fn = getattr(env_module, "build_env", None)
    if not callable(build_fn):
        raise ValueError("Environment module must expose build_env(sample, args)")
    try:
        return build_fn(sample=sample, args=args)
    except TypeError:
        return build_fn(sample, args)


def _init_trajectory_from_prompt(prompt: Any) -> list[dict[str, Any]]:
    if isinstance(prompt, list):
        return [deepcopy(message) for message in prompt if isinstance(message, dict)]
    return [{"role": "user", "content": prompt}]


def _append_trajectory_message(
    trajectory: list[dict[str, Any]], role: str, content: Any
) -> None:
    trajectory.append({"role": role, "content": content})


def _record_turn_tool_type(
    turn_tool_types: list[str], turn_index: int, credited_tool: str
) -> None:
    """Record process-credit type without allowing a turn's type to drift."""
    existing = turn_tool_types[turn_index]
    if existing not in {"unscored", credited_tool}:
        raise RuntimeError(
            f"turn {turn_index + 1} has conflicting credited tool types: "
            f"{existing!r} vs {credited_tool!r}"
        )
    turn_tool_types[turn_index] = credited_tool


def _credited_turns_for_event(
    *,
    effective_score: float,
    turn_index: int,
    tool: str,
    pending_grounding_turns: list[tuple[int, str]],
    pending_web_search_turns: list[tuple[int, str]],
) -> list[tuple[int, str, float]]:
    """Return equal-credit causal turns for one newly discovered clue."""
    if effective_score <= 0.0:
        return []
    credited = [(turn_index, tool, 1.0)]
    if tool == "image_search":
        localizers = [
            item for item in pending_grounding_turns
            if item[1] in {"timestamp_grounding", "spatio_grounding"}
        ]
        temporals = [item for item in pending_grounding_turns if item[1] == "temporal_grounding"]
        if localizers:
            credited.append((*localizers[-1], 1.0))
        if temporals:
            credited.append((*temporals[-1], 1.0))
    elif tool == "visit_page" and pending_web_search_turns:
        credited.append((*pending_web_search_turns[-1], 1.0))
    return credited


def _new_rewarded_clue_ids(
    matched_clue_ids: list[str], rewarded_clue_ids: set[str]
) -> list[str]:
    """Keep first-seen valid clue ids in judge order."""
    return list(dict.fromkeys(
        clue_id for clue_id in matched_clue_ids if clue_id not in rewarded_clue_ids
    ))


def _necessity_probe_map(metadata: dict[str, Any]) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Validate and index the v2 necessity-probe contract."""
    contract = metadata.get("necessary_probe")
    if not isinstance(contract, dict) or contract.get("schema_version") != 2:
        raise ValueError("necessary_probe schema_version=2 is required")
    for field in ("knowledge_query", "expected_answer"):
        if not isinstance(contract.get(field), str) or not contract[field].strip():
            raise ValueError(f"necessary_probe.{field} must be a non-empty string")
    probes = contract.get("visual_probes")
    if not isinstance(probes, list) or not probes:
        raise ValueError("necessary_probe.visual_probes must be a non-empty list")
    indexed: dict[int, dict[str, Any]] = {}
    for probe in probes:
        if not isinstance(probe, dict) or not isinstance(probe.get("entity_index"), int):
            raise ValueError("each visual probe requires an integer entity_index")
        index = probe["entity_index"]
        if index in indexed:
            raise ValueError(f"duplicate necessity entity_index: {index}")
        if not str(probe.get("canonical") or "").strip():
            raise ValueError(f"visual probe {index} requires canonical")
        if not str(probe.get("visual_description") or "").strip():
            raise ValueError(f"visual probe {index} requires visual_description")
        segment = probe.get("reference_segment")
        if not isinstance(segment, dict) or not isinstance(segment.get("source_step"), int):
            raise ValueError(f"visual probe {index} requires reference_segment.source_step")
        indexed[index] = probe
    return indexed, contract


def _probe_for_clue_id(clue_id: str, probes: dict[int, dict[str, Any]]) -> dict[str, Any]:
    match = re.fullmatch(r"E(\d+)", str(clue_id), re.IGNORECASE)
    if not match:
        raise ValueError(f"clue id cannot be mapped to necessity entity: {clue_id!r}")
    # NASA-GRPO's default IDs are one-based; necessity entity_index is zero-based.
    index = int(match.group(1)) - 1
    if index not in probes:
        raise ValueError(f"no necessity visual probe for clue {clue_id!r}")
    return probes[index]


def _necessity_weight(statuses: list[bool]) -> tuple[str, float]:
    """A multi-clue action is necessary when any matched new clue needs it."""
    if not statuses:
        raise ValueError("necessity decision is missing")
    necessary = any(statuses)
    return ("necessary", 1.0) if necessary else ("unnecessary", 0.5)


def _video_reference(sample: Sample) -> Any:
    metadata = sample.metadata or {}
    video = metadata.get("video_path") or metadata.get("videos")
    if video is None and sample.multimodal_inputs:
        video = sample.multimodal_inputs.get("videos")
    if isinstance(video, (list, tuple)):
        video = video[0] if video else None
    if not video:
        raise ValueError("necessity probe requires sample video_path/videos")
    return video


def _resolve_necessity_iteration_key(sample: Sample, *, evaluation: bool) -> Any:
    """Resolve the policy-step cache scope before per-sample fallbacks.

    Fresh samples normally do not carry ``sample.rollout_id`` yet.  Slime's
    rollout context is therefore authoritative and prevents necessity results
    from leaking across policy updates.
    """
    from slime.rollout import sample_hooks

    getter = getattr(sample_hooks, "get_current_rollout_id", None)
    current = getter() if callable(getter) else getattr(sample_hooks, "_current_rollout_id", None)
    if current is not None:
        return current
    if sample.rollout_id is not None:
        return sample.rollout_id
    metadata_value = (sample.metadata or {}).get("start_rollout_id")
    if metadata_value is not None:
        return metadata_value
    if evaluation:
        return "evaluation"
    raise ValueError("necessity cache requires current rollout context or sample rollout_id")


def _necessity_sample_id(sample: Sample) -> Any:
    value = (sample.metadata or {}).get("sample_id")
    if value is None:
        value = sample.index
    if value is None:
        raise ValueError("spatio necessity cache requires sample_id or sample.index")
    return value


def _timestamp_from_tool_call(assistant: str) -> Any:
    """Read timestamp from either legacy JSON or Qwen native tool syntax."""
    native = re.search(r"<parameter=timestamp>\s*(.*?)\s*</parameter>", assistant or "", re.S)
    if native:
        return native.group(1).strip().strip('"')
    match = re.search(r'"timestamp"\s*:\s*("[^"]*"|[-+]?\d+(?:\.\d+)?)', assistant or "")
    return match.group(1).strip('"') if match else None


def _bbox_from_tool_call(assistant: str) -> Any:
    native = re.search(r"<parameter=bbox>\s*(.*?)\s*</parameter>", assistant or "", re.S)
    raw = native.group(1).strip() if native else None
    if raw is None:
        marker = re.search(r'"bbox"\s*:\s*', assistant or "")
        if marker:
            raw = (assistant or "")[marker.end():]
    if not raw:
        return None
    try:
        return json.JSONDecoder().raw_decode(raw)[0]
    except (json.JSONDecodeError, TypeError):
        return None


def _bbox_for_necessity(value: Any) -> Any:
    """Convert the tool protocol's 0..1000 xyxy bbox to necessity's 0..1."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return value
    try:
        coordinates = [float(item) for item in value]
    except (TypeError, ValueError):
        return value
    if all(0.0 <= item <= 1.0 for item in coordinates):
        return coordinates
    if all(0.0 <= item <= 1000.0 for item in coordinates):
        return [item / 1000.0 for item in coordinates]
    return coordinates


def _normalize_observation_for_trajectory(observation: dict[str, Any]) -> dict[str, Any]:
    content = observation.get("obs_str", "")
    message: dict[str, Any] = {"role": observation.get("role", "user"), "content": content}
    if observation.get("tool_call_id"):
        message["tool_call_id"] = observation["tool_call_id"]
    multi_modal_data = observation.get("multi_modal_data") or {}
    if multi_modal_data:
        message["multi_modal_data"] = deepcopy(multi_modal_data)
    return message


def _encode_observation(tokenizer, processor, message: dict, metadata: dict | None, args: Any):
    """Encode observation message for generation and training.

    Returns:
        tuple[train_ids, rollout_ids, image_data, multimodal_train_inputs]
    """
    tools = metadata.get("tools") if metadata else None
    apply_kwargs = getattr(args, "apply_chat_template_kwargs", None) or {}

    trim_length = 0
    if getattr(args, "apply_chat_template", False):
        dummy = tokenizer.apply_chat_template(DUMMY_MESSAGES, tools=tools, tokenize=False, add_generation_prompt=False, **apply_kwargs)
        template_engine = processor if processor is not None else tokenizer
        formatted = template_engine.apply_chat_template(DUMMY_MESSAGES + [message], tools=tools, tokenize=False, add_generation_prompt=True, **apply_kwargs)
        trim_length = len(tokenizer.encode(dummy, add_special_tokens=False))
    else:
        formatted = [message]

    rollout_ids = tokenizer.encode(formatted, add_special_tokens=False)
    multimodal_inputs = None
    multimodal_train_inputs = None
    if processor:
        try:
            from qwen_vl_utils import process_vision_info
            images, video_items, video_kwargs = process_vision_info(
                [message], return_video_kwargs=True, return_video_metadata=True)
            multimodal_inputs = {}
            if images:
                multimodal_inputs["images"] = images
            if video_items:
                videos, metadata = zip(*video_items)
                multimodal_inputs.update(videos=list(videos), video_metadata=list(metadata), **video_kwargs)
        except ImportError:
            # Fallback: extract images from message content
            images = []
            content = message.get("content", [])
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "image":
                        images.append(item.get("image"))
                    elif isinstance(item, str) and (item.startswith("http") or os.path.exists(item)):
                        images.append(item)
            multimodal_inputs = {"images": images} if images else {}

        if multimodal_inputs.get("images") or multimodal_inputs.get("videos"):
            output = processor(text=formatted, **multimodal_inputs)
            raw_ids = output["input_ids"][0]
            prompt_ids = raw_ids.tolist() if hasattr(raw_ids, "tolist") else list(raw_ids)
            multimodal_train_inputs = {
                k: v for k, v in output.items()
                if k not in ("input_ids", "attention_mask")
            } or None
        else:
            prompt_ids = tokenizer.encode(formatted, add_special_tokens=False)
    else:
        prompt_ids = tokenizer.encode(formatted, add_special_tokens=False)

    if trim_length:
        prompt_ids = prompt_ids[trim_length:]
        rollout_ids = rollout_ids[trim_length:]

    image_data = []
    if multimodal_inputs and multimodal_inputs.get("images"):
        image_data = [encode_image_for_rollout_engine(img) for img in multimodal_inputs["images"]]
    if multimodal_inputs and multimodal_inputs.get("videos"):
        content = message.get("content", [])
        if isinstance(content, list):
            image_data.extend(
                item.get("video") for item in content
                if isinstance(item, dict) and item.get("type") == "video" and item.get("video")
            )

    return prompt_ids, rollout_ids, image_data, multimodal_train_inputs


def _merge_multimodal_inputs(chunks: list[dict | None]) -> dict | None:
    """Merge per-turn multimodal inputs by concatenating tensors."""
    if not chunks:
        return None
    values: dict[str, list] = {}
    for chunk in chunks:
        if not chunk:
            continue
        for k, v in chunk.items():
            if v is not None and isinstance(v, torch.Tensor) and v.numel() > 0:
                values.setdefault(k, []).append(v)
    if not values:
        return None
    result = {}
    for k, v in values.items():
        merged = torch.cat(v, dim=0)
        if merged.numel() > 0:
            result[k] = merged
    return result if result else None


import os

_HTTP_SESSION: aiohttp.ClientSession | None = None


def _get_http_session() -> aiohttp.ClientSession:
    global _HTTP_SESSION
    if _HTTP_SESSION is None or _HTTP_SESSION.closed:
        _HTTP_SESSION = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=12000))
    return _HTTP_SESSION


async def _run_inference(url: str, tokens: list[int], sampling_params: dict, image_data, *, text: str | None = None):
    """Call SGLang for one generation turn.

    For the first multimodal turn pass ``text`` (the formatted prompt string) so
    SGLang tokenises and expands image tokens internally.  Subsequent turns use
    ``input_ids`` (compressed tokeniser tokens + accumulated response/obs tokens).
    """
    payload = {"sampling_params": sampling_params, "return_logprob": True}
    if text is not None:
        payload["text"] = text
    else:
        payload["input_ids"] = tokens
    if image_data:
        # Native video paths are media inputs, not encoded images.  Sending an
        # mp4 path through image_data makes SGLang's image loader reject the
        # request with HTTP 400 before model inference starts.
        video_data = [item for item in image_data if isinstance(item, str) and item.lower().split("?", 1)[0].endswith((".mp4", ".mov", ".mkv", ".webm", ".avi"))]
        actual_image_data = [item for item in image_data if item not in video_data]
        if actual_image_data:
            payload["image_data"] = actual_image_data
        if video_data:
            payload["video_data"] = video_data

    session = _get_http_session()
    async with session.post(url, json=payload) as resp:
        if resp.status != 200:
            body = await resp.text()
            logger.error("SGLang /generate returned %s: %s", resp.status, body[:500])
            if "VideoDecodeError" in body:
                raise VideoDecodeError(body[:2000])
        resp.raise_for_status()
        output = await resp.json()

    response_text = output["text"]
    meta = output.get("meta_info", {})

    if "output_token_logprobs" in meta:
        new_tokens = [item[1] for item in meta["output_token_logprobs"]]
        new_logprobs = [item[0] for item in meta["output_token_logprobs"]]
    else:
        new_tokens, new_logprobs = [], []

    finish_type = meta.get("finish_reason", {}).get("type", "")
    return response_text, new_tokens, new_logprobs, finish_type


def _prepare_initial_multimodal_inputs(sample: Sample, processor, prompt, prompt_messages=None):
    """Prepare media for the prompt produced by the environment reset.

    The dataset's cached ``sample.multimodal_inputs`` can describe a different
    prompt (256 images), while AdaVDR reset replaces it with one native video.
    """
    if prompt_messages:
        from qwen_vl_utils import process_vision_info

        images, video_items, video_kwargs = process_vision_info(
            prompt_messages, return_video_kwargs=True, return_video_metadata=True)
        mm_inputs = {}
        if images:
            mm_inputs["images"] = images
        if video_items:
            videos, metadata = zip(*video_items)
            mm_inputs.update(videos=list(videos), video_metadata=list(metadata), **video_kwargs)
    else:
        mm_inputs = dict(sample.multimodal_inputs or {})
    if not mm_inputs:
        return None, None

    try:
        proc_output = processor(text=prompt, **mm_inputs)
        raw_ids = proc_output["input_ids"][0]
        prompt_ids = raw_ids.tolist() if hasattr(raw_ids, "tolist") else list(raw_ids)
        mm_train_inputs = {
            k: v for k, v in proc_output.items()
            if k not in ("input_ids", "attention_mask")
        } or None
        return prompt_ids, mm_train_inputs
    except Exception:
        logger.exception("_prepare_initial_multimodal_inputs failed; refusing text-only fallback")
        raise


def _prepare_initial_image_data(sample: Sample) -> list[str]:
    """Prepare initial image data from sample.

    Prefer reset-time raw_prompt media. Cached dataset images may belong to the
    pre-reset prompt and must not override its native video.
    """
    raw_prompt = (sample.metadata or {}).get("raw_prompt")
    if raw_prompt:
        from PIL import Image as _PILImage
        results = []
        for msg in raw_prompt:
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            for item in (msg.get("content") or []):
                if isinstance(item, dict) and item.get("type") == "image":
                    path = item.get("image")
                    if path:
                        try:
                            results.append(encode_image_for_rollout_engine(_PILImage.open(path).convert("RGB")))
                        except Exception:
                            logger.warning("failed to load initial image: %s", path)
                elif isinstance(item, dict) and item.get("type") == "video" and item.get("video"):
                    results.append(str(item["video"]))
            break
        if results:
            return results
    if sample.multimodal_inputs and sample.multimodal_inputs.get("images"):
        return [encode_image_for_rollout_engine(img) for img in sample.multimodal_inputs["images"]]
    return []


def _append_tokens(
    sample: Sample,
    train_response_tokens: list[int],
    all_response_tokens: list[int],
    assistant_positions: list[int],
    tokens: list[int],
    logprobs: list[float],
    loss_mask: int,
):
    """Append tokens to sample with specified loss_mask."""
    start = len(all_response_tokens)
    sample.tokens.extend(tokens)
    all_response_tokens.extend(tokens)
    sample.loss_mask.extend([loss_mask] * len(tokens))
    sample.rollout_log_probs.extend(logprobs)
    if loss_mask == 1:
        train_response_tokens.extend(tokens)
        assistant_positions.extend(range(start, start + len(tokens)))


async def _generate_once(args: Any, sample: Sample, sampling_params, evaluation: bool = False) -> Sample:
    """
    Main entry point for multi-turn Vision-DeepResearch tool-calling rollout.

    Key design:
    - Model outputs (assistant turns) have loss_mask=1 → participate in training
    - Tool observations have loss_mask=0 → do not participate in training
    """
    assert not args.partial_rollout, "Partial rollout not supported"

    # AdaVDR follows the evaluation contract: the clean system prompt says that tool
    # schemas are registered separately, so they must be supplied to Qwen's
    # chat template.  Do not fall back to the legacy Vision-DeepResearch
    # registry here; it contains a different four-tool contract.
    sample.metadata = sample.metadata or {}
    tools = sample.metadata.get("tools")
    expected_tool_names = {
        "temporal_grounding",
        "timestamp_grounding",
        "spatio_grounding",
        "image_search",
        "web_search",
        "visit_page",
    }
    actual_tool_names = {
        tool.get("function", {}).get("name")
        for tool in (tools or [])
        if isinstance(tool, dict)
    }
    if actual_tool_names != expected_tool_names:
        raise ValueError(
            "AdaVDR requires the six AdaVDR tool schemas in sample metadata; "
            f"expected {sorted(expected_tool_names)}, got {sorted(actual_tool_names)}"
        )

    # Init env and state
    env_module = _load_env_module(getattr(args, "rollout_interaction_env_path", None))
    max_turns = args.max_turns
    if max_turns is None:
        raise ValueError("max_turns must be set via --custom-config-path")

    from slime.rollout.sglang_rollout import GenerateState

    state = GenerateState(args)
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    env = _build_env(env_module, sample, args)

    # For phased/adaptive mode, restrict env to phase1 tools so that what
    # the env will execute matches what the model sees in its system prompt.
    _phase1_tool_names = sample.metadata.get("phase1_tool_names") if sample.metadata else None
    _phase2_tool_names = sample.metadata.get("phase2_tool_names") if sample.metadata else None
    if _phase1_tool_names and hasattr(env, "supported_tool_names"):
        env.supported_tool_names = list(_phase1_tool_names)

    # === Gym-style reset: env builds the (system, first user observation) pair
    # at runtime so {date} stays fresh and the tool list comes straight from
    # tools/registry.py. Overrides whatever slime's data pipeline rendered.
    user_obs_msg, _reset_info, system_message = await env.reset_async(sample)
    prompt_messages = [
        {"role": "system", "content": system_message},
        user_obs_msg,
    ]
    sample.metadata["raw_prompt"] = prompt_messages
    # env.question is set by env.reset() — used for terminal-reward judge prompt
    sample.metadata["question"] = getattr(env, "question", "")

    apply_kwargs = getattr(args, "apply_chat_template_kwargs", None) or {}
    # Render the compressed (one image-pad per image) form for sample.tokens.
    # This mirrors the evaluation's prepare_input(..., tools=TOOLS): the system
    # prompt is intentionally clean and the Qwen chat template registers the
    # schemas separately.
    rendered_prompt = await asyncio.to_thread(
        state.tokenizer.apply_chat_template,
        prompt_messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        **apply_kwargs,
    )
    sample.prompt = rendered_prompt

    # SGLang consumes compressed tokens; Megatron consumes processor-expanded
    # image-pad tokens aligned one-for-one with vision features.
    prompt_ids = await asyncio.to_thread(
        state.tokenizer.encode, rendered_prompt, add_special_tokens=False
    )
    rollout_tokens = list(prompt_ids)
    sample.tokens = list(prompt_ids)
    sample.loss_mask = sample.loss_mask or []
    sample.rollout_log_probs = sample.rollout_log_probs or []

    mm_train_inputs = None
    if state.processor:
        train_prompt_ids, mm_train_inputs = await asyncio.to_thread(
            _prepare_initial_multimodal_inputs,
            sample,
            state.processor,
            rendered_prompt,
            prompt_messages,
        )
        if train_prompt_ids is not None:
            sample.tokens = list(train_prompt_ids)
            image_token_id = state.tokenizer.convert_tokens_to_ids("<|image_pad|>")
            image_token_count = sample.tokens.count(image_token_id)
            image_feature_count = 0
            if mm_train_inputs and mm_train_inputs.get("image_grid_thw") is not None:
                grid = mm_train_inputs["image_grid_thw"]
                merge_size = int(state.processor.image_processor.merge_size)
                image_feature_count = int((grid.prod(dim=1) // (merge_size * merge_size)).sum().item())
            if image_token_count != image_feature_count:
                raise ValueError(f"Processor image-token/features mismatch before rollout: {image_token_count} tokens, {image_feature_count} features")
            video_token_id = state.tokenizer.convert_tokens_to_ids("<|video_pad|>")
            video_token_count = sample.tokens.count(video_token_id)
            video_feature_count = 0
            if mm_train_inputs and mm_train_inputs.get("video_grid_thw") is not None:
                grid = mm_train_inputs["video_grid_thw"]
                merge_size = int(state.processor.image_processor.merge_size)
                video_feature_count = int((grid.prod(dim=1) // (merge_size * merge_size)).sum().item())
            if video_token_count != video_feature_count:
                raise ValueError(f"Processor video-token/features mismatch before rollout: {video_token_count} tokens, {video_feature_count} features")
            logger.info(
                "Megatron multimodal prompt: image=%d/%d video=%d/%d tokens/features",
                image_token_count, image_feature_count, video_token_count, video_feature_count,
            )

    # Prepare initial images for sglang's image_data payload.
    current_images = []
    current_images = await asyncio.to_thread(_prepare_initial_image_data, sample)
    if current_images:
        logger.info("multimodal prompt: %d images", len(current_images))

    train_response_tokens: list[int] = []
    all_response_tokens: list[int] = []
    assistant_positions: list[int] = []
    trajectory = _init_trajectory_from_prompt(prompt_messages)
    mm_inputs_buffer: list = [mm_train_inputs] if mm_train_inputs else []
    budget = None
    if args.rollout_max_context_len:
        budget = args.rollout_max_context_len
    elif sampling_params.get("max_new_tokens"):
        budget = sampling_params["max_new_tokens"]

    max_tokens_per_turn = getattr(args, "max_tokens_per_turn", None)
    if max_tokens_per_turn is not None:
        max_tokens_per_turn = int(max_tokens_per_turn)
        if max_tokens_per_turn <= 0:
            raise ValueError("max_tokens_per_turn must be positive when set")

    sampling_params = deepcopy(sampling_params)
    sample.status = None

    # === Env-owned reward accumulator. Set on sample.reward at the end so
    # slime's `if sample.reward is None` guard at sglang_rollout.py:277 skips
    # the external RM call (we don't need --custom-rm-path anymore).
    total_reward = 0.0
    response_text = ""   # last assistant text; "" until first turn finishes
    env_emitted_done = False  # True when env.step returned done with a judge reward
    has_valid_answer = False
    hit_max_turn = False
    termination_reason = "unknown"
    nasa_grpo_mode = os.environ.get("TRAIN_METHOD", "grpo").strip().lower() == "nasa_grpo"
    nasa_grpo_clues = None
    turn_boundaries: list[int] = []
    turn_judgements: list[dict[str, Any]] = []
    turn_reward_mask: list[bool] = []
    turn_tool_types: list[str] = []
    turn_necessity: list[str] = []
    turn_necessity_weight: list[float] = []
    turn_clue_ids: list[list[str]] = []
    pending_grounding_turns: list[tuple[int, str]] = []
    pending_spatio_bbox: Any = None
    pending_web_search_turns: list[tuple[int, str]] = []
    rewarded_clue_ids: set[str] = set()
    judge_retry_count = 0
    necessity_runtime = None
    necessity_probes: dict[int, dict[str, Any]] = {}
    necessity_contract: dict[str, Any] = {}
    necessity_iteration_key: Any = None
    necessity_group_key: Any = None
    necessity_video: Any = None
    if nasa_grpo_mode:
        from adavdr.rewards.evidence import core_clues
        from adavdr.necessity.production import get_runtime as get_necessity_runtime

        nasa_grpo_clues = core_clues(sample.metadata)
        necessity_probes, necessity_contract = _necessity_probe_map(sample.metadata or {})
        necessity_runtime = get_necessity_runtime(args)
        necessity_iteration_key = _resolve_necessity_iteration_key(sample, evaluation=evaluation)
        necessity_group_key = getattr(sample, "group_index", None)
        if necessity_group_key is None:
            raise ValueError("necessity cache requires sample.group_index")
        necessity_video = _video_reference(sample)

    def tool_name(assistant: str) -> str:
        match = re.search(r"<function=([A-Za-z_][\w]*)>", assistant or "")
        if match:
            return match.group(1).casefold()
        match = re.search(r'"name"\s*:\s*"([A-Za-z_][\w]*)"', assistant or "")
        return match.group(1).casefold() if match else ""

    async def process_current_turn(turn_number, direct_context, assistant, observation):
        nonlocal judge_retry_count, pending_spatio_bbox
        if not nasa_grpo_mode or sample.metadata.get("reward_invalid"):
            return
        from adavdr.rewards.evidence import append_audit, merge_turn_credit, score_turn
        name = tool_name(assistant)
        turn_index = turn_number - 1
        # Every assistant turn has an aligned slot. Image/web search results and
        # visited pages can become process-reward events; causal prerequisite
        # turns receive explicit credit below.
        turn_judgements.append({"score": 0.0, "criteria": [], "matched_entities": [],
                                "new_entities": [], "error_type": None,
                                "explanation": "not a scored search/visit credit event"})
        turn_reward_mask.append(False)
        turn_tool_types.append("unscored")
        turn_necessity.append("unscored")
        turn_necessity_weight.append(0.0)
        turn_clue_ids.append([])
        if name == "temporal_grounding":
            pending_grounding_turns.clear()
            pending_spatio_bbox = None
            pending_grounding_turns.append((turn_index, name))
            return
        if name in {"timestamp_grounding", "spatio_grounding"}:
            pending_grounding_turns.append((turn_index, name))
            if name == "spatio_grounding":
                pending_spatio_bbox = _bbox_from_tool_call(assistant)
            return
        if name not in {"image_search", "web_search", "visit_page"}:
            return
        if name == "web_search":
            # A later visit_page is causally linked to the nearest preceding
            # web search. A newer search supersedes the older pending source.
            pending_web_search_turns.clear()
            pending_web_search_turns.append((turn_index, name))
        try:
            judgement, retries = await score_turn(
                question=sample.metadata.get("question", ""), answer=str(sample.label or ""),
                clues=nasa_grpo_clues, turn=turn_number, context=direct_context,
                assistant=assistant, observation=observation, tool_name=name,
            )
        except Exception as exc:
            sample.metadata["reward_invalid"] = True
            sample.metadata["reward_invalid_reason"] = f"anchor_judge: {type(exc).__name__}: {exc}"
            append_audit({"sample_id": sample.metadata.get("sample_id", sample.index),
                          "turn": turn_number, "valid": False,
                          "error": sample.metadata["reward_invalid_reason"]})
            return
        judge_retry_count += retries
        valid_clue_ids = {str(clue["id"]) for clue in nasa_grpo_clues}
        matched_clue_ids = [str(item) for item in judgement.get("matched_entities", [])
                            if str(item) in valid_clue_ids]
        new_clue_ids = _new_rewarded_clue_ids(matched_clue_ids, rewarded_clue_ids)
        raw_score = float(judgement.get("score", 0.0))
        base_effective_score = raw_score if raw_score > 0.0 and new_clue_ids else 0.0

        necessity_by_tool: dict[str, tuple[str, float]] = {}
        probe_keys: list[str] = []
        probe_status = "not_run"
        try:
            if base_effective_score > 0.0:
                if name in {"web_search", "visit_page"}:
                    web = await necessity_runtime.get_web_necessity(
                        iteration_key=necessity_iteration_key,
                        group_key=necessity_group_key,
                        knowledge_query=necessity_contract["knowledge_query"],
                        expected_answer=necessity_contract["expected_answer"],
                    )
                    necessity_by_tool["web_search"] = _necessity_weight([web.necessary])
                    necessity_by_tool["visit_page"] = _necessity_weight([web.necessary])
                    probe_status = "ok"
                else:
                    visual_decisions: list[tuple[dict[str, Any], Any, str]] = []
                    for clue_id in new_clue_ids:
                        probe = _probe_for_clue_id(clue_id, necessity_probes)
                        segment = probe["reference_segment"]
                        probe_key = f"E{probe['entity_index']}:step{segment['source_step']}"
                        probe_keys.append(probe_key)
                        visual = await necessity_runtime.get_visual_necessity(
                            iteration_key=necessity_iteration_key,
                            group_key=necessity_group_key,
                            probe_key=probe_key,
                            video=necessity_video,
                            visual_description=probe["visual_description"],
                            canonical_entity=probe["canonical"],
                            aliases=tuple(probe.get("aliases") or ()),
                        )
                        visual_decisions.append((probe, visual, probe_key))
                    necessity_by_tool["image_search"] = _necessity_weight(
                        [decision.image_search for _, decision, _ in visual_decisions]
                    )
                    necessity_by_tool["timestamp_grounding"] = necessity_by_tool["image_search"]
                    necessity_by_tool["temporal_grounding"] = _necessity_weight(
                        [decision.temporal_grounding for _, decision, _ in visual_decisions]
                    )
                    spatio_statuses: list[bool] = []
                    if any(tool == "spatio_grounding" for _, tool in pending_grounding_turns):
                        timestamp = _timestamp_from_tool_call(assistant)
                        for probe, visual, probe_key in visual_decisions:
                            spatio = await necessity_runtime.judge_spatio(
                                spatio_used=True,
                                image_search_necessary=visual.image_search,
                                video=necessity_video,
                                candidate_timestamp=timestamp,
                                canonical_entity=probe["canonical"],
                                aliases=tuple(probe.get("aliases") or ()),
                                iteration_key=necessity_iteration_key,
                                group_key=necessity_group_key,
                                probe_key=probe_key,
                                sample_id=_necessity_sample_id(sample),
                                normalized_bbox=_bbox_for_necessity(pending_spatio_bbox),
                            )
                            if spatio.spatio_grounding is None:
                                raise RuntimeError("called spatio necessity unexpectedly returned skipped")
                            spatio_statuses.append(spatio.spatio_grounding)
                        necessity_by_tool["spatio_grounding"] = _necessity_weight(spatio_statuses)
                    probe_status = "ok"
        except Exception as exc:
            sample.metadata["reward_invalid"] = True
            sample.metadata["reward_invalid_reason"] = (
                f"necessity_probe: {type(exc).__name__}: {exc}"
            )
            append_audit({
                "sample_id": sample.metadata.get("sample_id", sample.index),
                "turn": turn_number,
                "valid": False,
                "event": "necessity_probe_error",
                "source_tool": name,
                "clue_ids": new_clue_ids,
                "probe_keys": probe_keys,
                "error": sample.metadata["reward_invalid_reason"],
            })
            return

        effective_score = base_effective_score
        if effective_score > 0.0:
            rewarded_clue_ids.update(new_clue_ids)

        credited_turns = _credited_turns_for_event(
            effective_score=effective_score,
            turn_index=turn_index,
            tool=name,
            pending_grounding_turns=pending_grounding_turns,
            pending_web_search_turns=pending_web_search_turns,
        )
        for credited_index, credited_tool, multiplier in credited_turns:
            necessity_status, necessity_weight = necessity_by_tool[credited_tool]
            weighted_score = effective_score * necessity_weight
            turn_judgements[credited_index] = merge_turn_credit(
                turn_judgements[credited_index], judgement,
                score=weighted_score * multiplier, source_tool=name,
                credited_tool=credited_tool, multiplier=multiplier,
                new_clue_ids=new_clue_ids,
            )
            turn_judgements[credited_index]["necessity"] = necessity_status
            turn_judgements[credited_index]["necessity_weight"] = necessity_weight
            turn_judgements[credited_index]["raw_judge_score"] = raw_score
            turn_judgements[credited_index]["effective_score"] = weighted_score
            turn_judgements[credited_index]["probe_keys"] = list(probe_keys)
            turn_reward_mask[credited_index] = True
            _record_turn_tool_type(turn_tool_types, credited_index, credited_tool)
            turn_necessity[credited_index] = necessity_status
            turn_necessity_weight[credited_index] = necessity_weight
            turn_clue_ids[credited_index] = list(dict.fromkeys(
                turn_clue_ids[credited_index] + new_clue_ids
            ))
        if name == "image_search":
            pending_grounding_turns.clear()
            pending_spatio_bbox = None
        if name == "visit_page":
            pending_web_search_turns.clear()
        audit_judgement = dict(judgement)
        audit_judgement["raw_score"] = raw_score
        audit_judgement["base_effective_score"] = effective_score
        audit_judgement["effective_scores"] = {
            tool: effective_score * weight
            for tool, (_, weight) in necessity_by_tool.items()
        }
        audit_judgement["score"] = max(
            audit_judgement["effective_scores"].values(), default=0.0
        )
        audit_judgement["necessity"] = {
            tool: {"status": status, "weight": weight}
            for tool, (status, weight) in necessity_by_tool.items()
        }
        audit_judgement["probe_keys"] = probe_keys
        audit_judgement["probe_status"] = probe_status
        audit_judgement["newly_rewarded_clue_ids"] = new_clue_ids
        audit_judgement["duplicate_clue_hit"] = bool(matched_clue_ids and not new_clue_ids)
        append_audit({"sample_id": sample.metadata.get("sample_id", sample.index),
                      "turn": turn_number, "boundary": turn_boundaries[-1],
                      "valid": True, "retries": retries, "event": f"{name}_result",
                      "source_tool": name,
                      "credited_turns": [{
                          "turn": index + 1, "tool": tool, "causal_multiplier": multiplier,
                          "necessity": necessity_by_tool[tool][0],
                          "necessity_weight": necessity_by_tool[tool][1],
                          "effective_score": effective_score * necessity_by_tool[tool][1] * multiplier,
                      } for index, tool, multiplier in credited_turns],
                      **audit_judgement})

    try:

        force_answer_on_last_turn = bool(
            getattr(args, "force_answer_on_last_turn", False)
        )

        # === Phased rollout: read transition payload set by the producer ===
        # The async data producer (phased mode) stashes:
        #   metadata["phase_switch_turn"]:   int, the turn at which to switch
        #   metadata["phase_transition_text"]: synthetic user message that
        #                                      re-declares the full toolset.
        # Single-mode rollouts have neither, so the injection is a no-op.
        phase_switch_turn = (
            sample.metadata.get("phase_switch_turn") if sample.metadata else None
        )
        phase_transition_text = (
            sample.metadata.get("phase_transition_text") if sample.metadata else None
        )

        # === Adaptive rollout state ===
        rollout_mode = sample.metadata.get("rollout_mode", "single") if sample.metadata else "single"
        adaptive_phase1_force_turns = sample.metadata.get("adaptive_phase1_force_turns", 0) if sample.metadata else 0
        adaptive_phase1_max_turns = sample.metadata.get("adaptive_phase1_max_turns", 0) if sample.metadata else 0
        visual_end_marker = sample.metadata.get("visual_end_marker", "[Visual exploration complete]") if sample.metadata else "[Visual exploration complete]"
        adaptive_transitioned = False   # have we injected the full-tool transition?
        need_adaptive_transition = False  # marker detected last turn → inject this turn

        for turn in range(max_turns):
            # Check budget
            if budget is not None and budget <= 0:
                sample.status = Sample.Status.TRUNCATED
                termination_reason = "response_budget_exhausted"
                break

            # === Step 0a: Phase 1 → Phase 2 switch (phased / adaptive) ===
            # Phased mode: inject at the fixed boundary turn.
            # Adaptive mode: inject when model emitted the end marker (previous
            # turn) OR when the max visual-phase turn is reached.
            _inject_phase_transition = False
            if phase_transition_text:
                if rollout_mode == "adaptive" and not adaptive_transitioned:
                    if need_adaptive_transition or (
                        adaptive_phase1_max_turns > 0 and turn == adaptive_phase1_max_turns
                    ):
                        _inject_phase_transition = True
                        adaptive_transitioned = True
                        need_adaptive_transition = False
                        logger.info("[adaptive] turn %d: injecting full-tool transition", turn)
                elif rollout_mode != "adaptive" and phase_switch_turn is not None and turn == phase_switch_turn:
                    _inject_phase_transition = True

            if _inject_phase_transition:
                transition_msg = {
                    "role": "user",
                    "content": [{"type": "text", "text": phase_transition_text}],
                }
                _append_trajectory_message(trajectory, "user", phase_transition_text)
                t_ids, t_rollout_ids, _t_images, t_mm_train = await asyncio.to_thread(
                    _encode_observation,
                    state.tokenizer, state.processor, transition_msg,
                    sample.metadata, args,
                )
                if (
                    state.tokenizer.bos_token_id
                    and t_ids
                    and t_ids[0] == state.tokenizer.bos_token_id
                ):
                    t_ids = t_ids[1:]
                _append_tokens(
                    sample,
                    train_response_tokens,
                    all_response_tokens,
                    assistant_positions,
                    t_ids,
                    [0.0] * len(t_ids),
                    loss_mask=0,
                )
                rollout_tokens.extend(t_rollout_ids)
                mm_inputs_buffer.append(t_mm_train)
                # Switch env to phase2 tools so execution matches the new prompt.
                if _phase2_tool_names and hasattr(env, "supported_tool_names"):
                    env.supported_tool_names = list(_phase2_tool_names)

            # === Step 0: Final-turn forcing (rollout-only opt-in) ===
            # On the last allowed turn, push a synthetic user message telling
            # the model: no more tool calls — produce <answer>...</answer> now
            # from whatever evidence it has accumulated. Salvages an answer
            # instead of ending the rollout on an unanswered tool response.
            # Gated by args.force_answer_on_last_turn so evaluation runs are
            # unaffected.
            if (
                force_answer_on_last_turn
                and max_turns > 1
                and turn == max_turns - 1
            ):
                force_text = (
                    "You have reached the final allowed turn. Do NOT call any more tools. "
                    "Based on all the information gathered above, write your best final answer now, "
                    "wrapped in <answer></answer> tags."
                )
                force_msg = {
                    "role": "user",
                    "content": [{"type": "text", "text": force_text}],
                }
                _append_trajectory_message(trajectory, "user", force_text)
                force_ids, force_rollout_ids, _force_images, force_mm_train = await asyncio.to_thread(
                    _encode_observation,
                    state.tokenizer, state.processor, force_msg,
                    sample.metadata, args,
                )
                if (
                    state.tokenizer.bos_token_id
                    and force_ids
                    and force_ids[0] == state.tokenizer.bos_token_id
                ):
                    force_ids = force_ids[1:]
                _append_tokens(
                    sample,
                    train_response_tokens,
                    all_response_tokens,
                    assistant_positions,
                    force_ids,
                    [0.0] * len(force_ids),
                    loss_mask=0,
                )
                rollout_tokens.extend(force_rollout_ids)
                mm_inputs_buffer.append(force_mm_train)

            # === Step 1: Model Generation (loss_mask=1) ===
            direct_context = deepcopy(trajectory[-1]) if trajectory else None
            turn_max_new_tokens = budget
            if max_tokens_per_turn is not None:
                turn_max_new_tokens = (
                    min(budget, max_tokens_per_turn)
                    if budget is not None
                    else max_tokens_per_turn
                )
            cur_params = (
                {**sampling_params, "max_new_tokens": turn_max_new_tokens}
                if turn_max_new_tokens is not None
                else sampling_params
            )
            # First turn with images: send text so SGLang handles image token expansion
            # internally.  Subsequent turns use accumulated input_ids.
            use_text = (turn == 0 and current_images and isinstance(sample.prompt, str))
            response_text, new_tokens, new_logprobs, finish_type = await _run_inference(
                url, rollout_tokens, cur_params, current_images,
                text=sample.prompt if use_text else None,
            )
            _append_trajectory_message(trajectory, "assistant", response_text)

            _append_tokens(
                sample,
                train_response_tokens,
                all_response_tokens,
                assistant_positions,
                new_tokens,
                new_logprobs,
                loss_mask=1,  # Model outputs participate in training
            )
            if not new_tokens:
                raise RuntimeError(f"assistant turn {turn + 1} produced no tokens")
            # This index is in the response-side layout used by loss_mask.  It
            # therefore remains exact even when tool/video observations are
            # inserted between assistant turns.
            turn_boundaries.append(len(all_response_tokens) - 1)
            rollout_tokens.extend(new_tokens)
            if budget is not None:
                budget -= len(new_tokens)

            # Check finish type
            if finish_type in ("length", "abort"):
                await process_current_turn(turn + 1, direct_context, response_text, None)
                sample.status = Sample.Status.TRUNCATED if finish_type == "length" else Sample.Status.ABORTED
                termination_reason = f"generation_{finish_type}"
                break

            # === Step 2: Environment Processing (env owns reward) ===
            observation, step_reward, done, info = await env.step_async(response_text)
            total_reward += float(step_reward)
            if info.get("final_answer"):
                has_valid_answer = True
                termination_reason = "answer"
            error_type = info.get("error_type")
            if info.get("bad_pattern"):
                sample.metadata["bad_pattern"] = True
                sample.metadata["bad_pattern_error_type"] = str(error_type or "unknown")
                sample.metadata["bad_pattern_turn"] = turn + 1
                sample.metadata["bad_pattern_error_detail"] = _redact_bad_pattern_debug(
                    info.get("error_detail")
                )
                sample.metadata["bad_pattern_tool_call"] = _redact_bad_pattern_debug(
                    info.get("tool_call")
                )
                sample.metadata["bad_pattern_raw_response"] = _redact_bad_pattern_debug(response_text)
            if nasa_grpo_mode and getattr(env, "reward_invalid_reason", None):
                sample.metadata["reward_invalid"] = True
                sample.metadata["reward_invalid_reason"] = env.reward_invalid_reason
            trajectory_observation = _normalize_observation_for_trajectory(observation)
            if trajectory_observation["content"]:
                trajectory.append(trajectory_observation)

            await process_current_turn(turn + 1, direct_context, response_text, trajectory_observation)

            if done:
                # Env emitted a natural done (saw <answer> and called the judge,
                # or hit consecutive-error / is_final_turn). Reward is already
                # in `total_reward`; do not call compute_final_reward.
                env_emitted_done = True
                sample.status = Sample.Status.COMPLETED
                if not has_valid_answer and turn + 1 >= max_turns:
                    hit_max_turn = True
                    termination_reason = "max_turns_no_answer"
                elif not has_valid_answer and termination_reason == "unknown":
                    termination_reason = str(error_type or "no_answer")
                break

            # === Adaptive: detect visual end marker (optional phase only) ===
            # Turns [0, adaptive_phase1_force_turns) are forced visual;
            # starting from adaptive_phase1_force_turns the model may signal
            # "视觉探索部分已结束" to voluntarily end the visual phase.
            if (
                rollout_mode == "adaptive"
                and not adaptive_transitioned
                and not need_adaptive_transition
                and turn >= adaptive_phase1_force_turns
                and visual_end_marker in response_text
            ):
                need_adaptive_transition = True
                logger.info("[adaptive] turn %d: visual end marker detected, will transition next turn", turn)

            # === Step 3: Encode Observation (loss_mask=0) ===
            next_msg = env.format_observation(observation)
            obs_ids, obs_rollout_ids, obs_images, obs_mm_train_inputs = await asyncio.to_thread(
                _encode_observation,
                state.tokenizer,
                state.processor,
                next_msg,
                sample.metadata,
                args,
            )

            # Remove BOS token if present
            if state.tokenizer.bos_token_id and obs_ids and obs_ids[0] == state.tokenizer.bos_token_id:
                obs_ids = obs_ids[1:]

            _append_tokens(
                sample,
                train_response_tokens,
                all_response_tokens,
                assistant_positions,
                obs_ids,
                [0.0] * len(obs_ids),
                loss_mask=0,  # Tool observations do NOT participate in training
            )
            rollout_tokens.extend(obs_rollout_ids)

            # === Step 4: Accumulate Images ===
            if obs_images:
                current_images.extend(obs_images)
            if observation.get("multi_modal_data"):
                sample.multimodal_inputs = sample.multimodal_inputs or {}
                for k, v in observation["multi_modal_data"].items():
                    if v:
                        sample.multimodal_inputs.setdefault(k, []).extend(v)
            mm_inputs_buffer.append(obs_mm_train_inputs)

            # === Step 5: Check Max Turns ===
            if turn + 1 >= max_turns:
                sample.status = Sample.Status.COMPLETED
                hit_max_turn = True
                termination_reason = "max_turns_no_answer"
                break

        # === Finalize ===
        if sample.status is None:
            sample.status = Sample.Status.COMPLETED

        # Merge multimodal inputs
        sample.multimodal_train_inputs = _merge_multimodal_inputs(mm_inputs_buffer)

        # Decode response (only assistant tokens)
        sample.response = state.tokenizer.decode(train_response_tokens, skip_special_tokens=False)
        sample.response_length = len(all_response_tokens)

        # === Terminal reward for non-natural exits ===
        # If the env didn't emit done=True (i.e. loop broke via budget /
        # finish_type length|abort / max_turns hit on a tool turn), judge the
        # last assistant text so a model that ran out of room still gets
        # credit for the best partial answer it produced.
        if not env_emitted_done and response_text and not hit_max_turn and not sample.metadata.get("reward_invalid"):
            try:
                terminal_reward = await env.compute_final_reward(response_text)
                total_reward += float(terminal_reward)
                if nasa_grpo_mode and getattr(env, "reward_invalid_reason", None):
                    sample.metadata["reward_invalid"] = True
                    sample.metadata["reward_invalid_reason"] = env.reward_invalid_reason
            except Exception as exc:
                logger.warning("compute_final_reward failed: %s", exc)

        # Completion shaping aligned with adavdr: a valid terminal answer
        # is judged as 1/0, while a well-formed tool trajectory that consumes
        # all 20 turns without answering is strictly worse than an ordinary
        # wrong answer. Process credit is removed on that failed trajectory so
        # successful clue retrieval cannot pay for endless tool use.
        if nasa_grpo_mode and hit_max_turn and not has_valid_answer:
            total_reward = -0.5
            for item in turn_judgements:
                item["score"] = 0.0
                item["completion_gate"] = "max_turns_no_answer"
            turn_reward_mask = [False] * len(turn_reward_mask)
            turn_tool_types = ["unscored"] * len(turn_tool_types)
            turn_necessity = ["unscored"] * len(turn_necessity)
            turn_necessity_weight = [0.0] * len(turn_necessity_weight)
            turn_clue_ids = [[] for _ in turn_clue_ids]

        # Hand reward to slime. The check at sglang_rollout.py:277
        # (`if sample.reward is None`) then skips the external RM path.
        sample.reward = float(total_reward)

        # Store assistant positions and full trajectory for debugging/analysis
        sample.metadata["student_assistant_response_positions"] = assistant_positions
        sample.metadata["trajectory"] = trajectory
        sample.metadata["conversation"] = trajectory
        sample.metadata["turn_boundaries"] = turn_boundaries
        sample.metadata["has_valid_answer"] = has_valid_answer
        sample.metadata["hit_max_turn"] = hit_max_turn
        sample.metadata["termination_reason"] = termination_reason
        if nasa_grpo_mode:
            if not sample.metadata.get("reward_invalid"):
                aligned_lengths = {
                    "turn_scores": len(turn_judgements),
                    "turn_reward_mask": len(turn_reward_mask),
                    "turn_boundaries": len(turn_boundaries),
                    "turn_tool_types": len(turn_tool_types),
                    "turn_necessity": len(turn_necessity),
                    "turn_necessity_weight": len(turn_necessity_weight),
                    "turn_clue_ids": len(turn_clue_ids),
                }
                if len(set(aligned_lengths.values())) != 1:
                    raise RuntimeError(f"NASA-GRPO turn metadata is misaligned: {aligned_lengths}")
            sample.metadata["nasa_grpo_turn_judgements"] = turn_judgements
            sample.metadata["nasa_grpo_judge_retry_count"] = judge_retry_count
            sample.train_metadata = {
                "outcome_reward": float(total_reward),
                "turn_scores": [item["score"] for item in turn_judgements],
                "turn_reward_mask": turn_reward_mask,
                "turn_boundaries": turn_boundaries,
                "turn_tool_types": turn_tool_types,
                "turn_necessity": turn_necessity,
                "turn_necessity_weight": turn_necessity_weight,
                "turn_clue_ids": turn_clue_ids,
                "judge_retry_count": judge_retry_count,
            }

        return sample

    finally:
        try:
            await env.close()
        except Exception:
            pass


async def generate(args: Any, sample: Sample, sampling_params, evaluation: bool = False) -> Sample:
    """Generate a clean full trajectory, retrying model bad patterns twice.

    Each retry starts from the same pristine sample/prompt. The first two bad
    trajectories are discarded. If all three attempts fail, the final
    completion is retained for observability but fully masked from training.
    Tool/backend execution failures are not bad patterns and are never retried
    here.
    """
    configured_attempts = int(os.environ.get("BAD_PATTERN_MAX_ATTEMPTS", "3"))
    max_attempts = 1 if evaluation else max(1, configured_attempts)
    pristine_sample = deepcopy(sample)
    failures: list[dict[str, Any]] = []

    for attempt in range(1, max_attempts + 1):
        attempt_sample = deepcopy(pristine_sample)
        try:
            result = await _generate_once(args, attempt_sample, sampling_params, evaluation=evaluation)
        except VideoDecodeError as exc:
            attempt_sample.metadata = attempt_sample.metadata or {}
            attempt_sample.metadata.update(video_decode_invalid=True, reward_invalid=True,
                reward_invalid_reason="video_decode_failed", video_decode_error=str(exc)[:2000])
            attempt_sample.status = Sample.Status.ABORTED
            attempt_sample.response = ""
            attempt_sample.response_length = 0
            attempt_sample.reward = 0.0
            attempt_sample.loss_mask = []
            attempt_sample.rollout_log_probs = []
            logger.error("Rejecting video decode failure sample=%s: %s",
                attempt_sample.metadata.get("sample_id"), str(exc)[:2000])
            return attempt_sample
        result.metadata = result.metadata or {}
        result.metadata["bad_pattern_attempt"] = attempt
        result.metadata["bad_pattern_max_attempts"] = max_attempts

        if not result.metadata.get("bad_pattern"):
            result.metadata["bad_pattern_retry_count"] = attempt - 1
            result.metadata["bad_pattern_failed_attempts"] = failures
            return result

        failures.append(
            {
                "attempt": attempt,
                "error_type": result.metadata.get("bad_pattern_error_type"),
                "turn": result.metadata.get("bad_pattern_turn"),
                "error_detail": result.metadata.get("bad_pattern_error_detail"),
                "tool_call": result.metadata.get("bad_pattern_tool_call"),
                "raw_response": result.metadata.get("bad_pattern_raw_response"),
            }
        )
        logger.warning(
            "bad pattern in full trajectory attempt %d/%d "
            "(sample=%s, turn=%s, type=%s, detail=%r, tool_call=%r, raw_response=%r)",
            attempt,
            max_attempts,
            getattr(result, "index", None),
            result.metadata.get("bad_pattern_turn"),
            result.metadata.get("bad_pattern_error_type"),
            result.metadata.get("bad_pattern_error_detail"),
            result.metadata.get("bad_pattern_tool_call"),
            result.metadata.get("bad_pattern_raw_response"),
        )

        if attempt == max_attempts:
            result.loss_mask = [0] * len(result.loss_mask or [])
            result.metadata["bad_pattern_retry_count"] = attempt - 1
            result.metadata["bad_pattern_failed_attempts"] = failures
            result.metadata["bad_pattern_training_masked"] = True
            if result.train_metadata:
                result.train_metadata["turn_reward_mask"] = [
                    False for _ in result.train_metadata.get("turn_reward_mask", [])
                ]
                result.train_metadata["turn_tool_types"] = [
                    "unscored" for _ in result.train_metadata.get("turn_tool_types", [])
                ]
                result.train_metadata["turn_necessity"] = [
                    "unscored" for _ in result.train_metadata.get("turn_necessity", [])
                ]
                result.train_metadata["turn_necessity_weight"] = [
                    0.0 for _ in result.train_metadata.get("turn_necessity_weight", [])
                ]
                result.train_metadata["turn_clue_ids"] = [
                    [] for _ in result.train_metadata.get("turn_clue_ids", [])
                ]
            return result

    raise AssertionError("unreachable bad-pattern retry loop")
