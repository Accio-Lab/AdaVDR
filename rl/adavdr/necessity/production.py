"""Production adapters that bind :class:`NecessaryRuntime` to AdaVDR services."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import aiohttp

from adavdr.necessity.necessary import NecessaryRuntime, _debug_trace, configure_runtime


_FORMAT_PROBE_INSTRUCTION = (
    "Convert the model output below into the required strict JSON object. "
    "Extract only an explicit final entity identification and its explicit final timestamp; "
    "do not infer an entity from frame-by-frame narration. If the text only lists frames or "
    "scenes without a final identification, return an empty entity and null timestamp. "
    "Normalize timestamp notation without changing its value: MM:SS has exactly two fields "
    "and MUST become 00:MM:SS by prefixing 00: (example: 04:06 becomes 00:04:06, NEVER "
    "04:06:00); an existing HH:MM:SS stays unchanged. "
    "If no entity is explicitly identified, use an empty string. If no final MM:SS or "
    "HH:MM:SS timestamp is explicitly selected, use null. "
    "Return exactly {\"entity\": \"string\", \"timestamp\": \"HH:MM:SS\" or null}.\n"
    "Model output:\n"
)


def _json_object(text: str) -> dict[str, Any]:
    """Return the last complete JSON object embedded in a model response."""
    value = str(text or "").strip()
    try:
        parsed = json.loads(value)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # raw_decode avoids the greedy-regex failure when reasoning contains braces,
    # and also works when <think> was never closed before the final JSON.
    decoder = json.JSONDecoder()
    candidates: list[tuple[int, int, dict[str, Any]]] = []
    for start, char in enumerate(value):
        if char != "{":
            continue
        try:
            candidate, consumed = decoder.raw_decode(value[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            candidates.append((start + consumed, start, candidate))
    if not candidates:
        raise ValueError("necessary probe returned no complete JSON object")
    # Prefer the object ending latest; if nested objects share an end, choose
    # the outer one (earlier start).
    return max(candidates, key=lambda item: (item[0], -item[1]))[2]


def _safe_output_excerpt(text: str, limit: int = 500) -> str:
    value = str(text or "")
    value = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1[REDACTED]", value)
    value = re.sub(
        r"(?i)((?:api[_-]?key|authorization|cookie|password|secret|token)\s*[:=]\s*)[^\s,;]+",
        r"\1[REDACTED]",
        value,
    )
    return value[-limit:]


def _video_path(video: Any) -> str:
    if isinstance(video, (str, Path)):
        return str(Path(video).resolve())
    if isinstance(video, dict):
        value = video.get("video_path") or video.get("video") or video.get("path")
        if value:
            return str(Path(value).resolve())
    raise ValueError(f"unsupported video reference: {type(video).__name__}")


def _extract_frame(video: Any, timestamp: float, work_dir: Path) -> Path:
    source = Path(_video_path(video))
    if not source.is_file():
        raise ValueError(f"video does not exist: {source}")
    digest = hashlib.sha256(f"{source}:{timestamp:.3f}".encode()).hexdigest()[:20]
    output = work_dir / f"frame_{digest}_{timestamp:.3f}.jpg"
    if output.is_file() and output.stat().st_size:
        return output
    work_dir.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.jpg")
    try:
        subprocess.run(
            [
                os.environ.get("NECESSARY_FFMPEG", "ffmpeg"),
                "-nostdin", "-loglevel", "error", "-y", "-threads", "1",
                "-filter_threads", "1", "-ss", f"{timestamp:.3f}", "-i", str(source),
                "-frames:v", "1", "-q:v", "2", str(temporary),
            ],
            check=True,
            timeout=float(os.environ.get("NECESSARY_FFMPEG_TIMEOUT", "60")),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if not temporary.is_file() or not temporary.stat().st_size:
            raise RuntimeError("ffmpeg produced an empty frame")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


async def _policy_generate(
    args: Any, prompt: str, media_path: str | None = None, *, max_new_tokens: int | None = None
) -> str:
    """Use the current rollout policy through the existing SGLang path."""

    # Lazy imports avoid a module cycle when rollout.py imports get_runtime.
    from adavdr.rollout.gold_utils import get_student_tokenizer
    from adavdr.rollout.generate import _run_inference

    tokenizer = get_student_tokenizer(args.hf_checkpoint)
    content: Any = prompt
    image_data = None
    if media_path:
        kind = "video" if media_path.lower().split("?", 1)[0].endswith(
            (".mp4", ".mov", ".mkv", ".webm", ".avi")
        ) else "image"
        content = [{"type": kind, kind: media_path}, {"type": "text", "text": prompt}]
        image_data = [media_path]
    rendered = await asyncio.to_thread(
        tokenizer.apply_chat_template,
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    sampling = {
        "temperature": 0.0,
        "max_new_tokens": max_new_tokens or int(os.environ.get("NECESSARY_MAX_NEW_TOKENS", "256")),
        "skip_special_tokens": True,
    }
    text, _, _, _ = await _run_inference(url, [], sampling, image_data, text=rendered)
    return text


async def _generate_json_probe(
    args: Any, prompt: str, media_path: str, *, label: str,
    required_keys: tuple[str, ...] = ("entity", "timestamp"),
) -> dict[str, Any]:
    attempts = max(1, int(os.environ.get("NECESSARY_POLICY_JSON_ATTEMPTS", "2")))
    max_tokens = int(os.environ.get("NECESSARY_VIDEO_MAX_NEW_TOKENS", "768"))
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        raw = ""
        try:
            raw = await asyncio.wait_for(
                _policy_generate(args, prompt, media_path, max_new_tokens=max_tokens),
                timeout=float(os.environ.get("NECESSARY_POLICY_TIMEOUT", "180")),
            )
            parsed = await _judge_json(_FORMAT_PROBE_INSTRUCTION + str(raw or ""))
            if not isinstance(parsed, dict):
                raise ValueError("necessary probe response must be one JSON object")
            missing = [key for key in required_keys if key not in parsed]
            if missing:
                raise ValueError(f"necessary probe JSON missing keys: {missing}")
            if set(parsed) != set(required_keys):
                raise ValueError("necessary probe JSON contains unexpected keys")
            if "entity" in parsed and not isinstance(parsed["entity"], str):
                raise ValueError("necessary probe entity must be a string")
            if "timestamp" in parsed and not (
                parsed["timestamp"] is None
                or isinstance(parsed["timestamp"], str)
                and re.fullmatch(r"(?:[0-9]{2,}):[0-5][0-9]:[0-5][0-9]", parsed["timestamp"])
            ):
                raise ValueError("necessary probe timestamp must be HH:MM:SS or null")
            return parsed
        except (asyncio.TimeoutError, ValueError, RuntimeError) as exc:
            last_error = exc
            _debug_trace({
                "event": "necessary_policy_json_parse_error",
                "probe_type": label,
                "attempt": attempt,
                "max_attempts": attempts,
                "output_chars": len(raw),
                "output_excerpt": _safe_output_excerpt(raw),
                "error": str(exc),
            })
    raise RuntimeError(f"{label} returned invalid JSON after {attempts} attempts") from last_error


async def _judge_json(prompt: str) -> dict[str, Any]:
    base = os.environ.get("NASA_GRPO_ANCHOR_API_BASE", "").rstrip("/")
    model = os.environ.get("NASA_GRPO_ANCHOR_MODEL_NAME", "")
    if not base or not model:
        raise RuntimeError("NASA_GRPO_ANCHOR_API_BASE and NASA_GRPO_ANCHOR_MODEL_NAME are required")
    url = base if base.endswith("/chat/completions") else base + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if os.environ.get("NASA_GRPO_ANCHOR_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['NASA_GRPO_ANCHOR_API_KEY']}"
    attempts = int(os.environ.get("NECESSARY_JUDGE_MAX_ATTEMPTS", "3"))
    timeout = aiohttp.ClientTimeout(total=float(os.environ.get("NECESSARY_JUDGE_TIMEOUT", "120")))
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(url, headers=headers, json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                }) as response:
                    body = await response.text()
                    response.raise_for_status()
                    return _json_object(json.loads(body)["choices"][0]["message"]["content"])
        except Exception as exc:
            last_error = exc
            if attempt + 1 < attempts:
                await asyncio.sleep(float(os.environ.get("NECESSARY_JUDGE_RETRY_SECONDS", "2")))
    raise RuntimeError(f"necessary judge failed after {attempts} attempts") from last_error


async def _semantic_match(candidate: Any, expected: str, aliases: tuple[str, ...], kind: str) -> bool:
    payload = {"candidate": candidate, "expected": expected, "aliases": list(aliases), "kind": kind}
    result = await _judge_json(
        "Judge semantic identity/answer consistency. Use only the JSON input. "
        "For image-search results, require that titles/snippets identify the expected entity. "
        "Return JSON only as {\"match\": true|false, \"reason\": \"short\"}.\nInput:\n"
        + json.dumps(payload, ensure_ascii=False, default=str)
    )
    return bool(result.get("match"))


def create_runtime(args: Any) -> NecessaryRuntime:
    """Create a production runtime backed by current-policy and AdaVDR providers."""

    work_dir = Path(os.environ.get("NECESSARY_WORK_DIR", "/tmp/adavdr_necessary"))

    async def answer_without_tools(question: str) -> str:
        return await _policy_generate(args, question + "\nAnswer directly and concisely. Do not use tools.")

    async def probe_full_video(video: Any, description: str) -> dict[str, Any]:
        prompt = f"""Identify the entity described below directly from the complete video and give one frame timestamp in HH:MM:SS format where it appears.
Visual description: {description}
Do not use tools. Do not think aloud. Do not include analysis, Markdown, or code fences.
Your first character must be {{ and your last character must be }}.
Return exactly one JSON object with this schema:
{{"entity": "concise name or empty string", "timestamp": "00:00:12"}}
Use null for timestamp when no relevant frame is found."""
        return await _generate_json_probe(
            args, prompt, _video_path(video), label="full_video",
            required_keys=("entity", "timestamp"),
        )

    async def answers_match(answer: str, expected: str) -> bool:
        return await _semantic_match(answer, expected, (), "knowledge_answer")

    async def entities_match(candidate: Any, canonical: str, aliases: tuple[str, ...]) -> bool:
        return await _semantic_match(candidate, canonical, aliases, "entity")

    async def timestamp_contains_entity(
        video: Any, timestamp: float, canonical: str, aliases: tuple[str, ...], description: str
    ) -> bool:
        frame = await asyncio.to_thread(_extract_frame, video, timestamp, work_dir)
        prompt = f"Identify the relevant visible entity. Visual description: {description}\nAnswer with its concise name only."
        answer = await _policy_generate(args, prompt, str(frame))
        return await entities_match(answer, canonical, aliases)

    async def full_frame_image_search(video: Any, timestamp: float) -> Any:
        from adavdr.tools import providers

        frame = await asyncio.to_thread(_extract_frame, video, timestamp, work_dir)
        return await asyncio.wait_for(
            asyncio.to_thread(
                providers.image_search,
                str(frame),
                str(work_dir),
                "",
                int(os.environ.get("NECESSARY_IMAGE_SEARCH_LIMIT", "10")),
                {"video_path": _video_path(video), "timestamp_seconds": timestamp, "grounding": "timestamp"},
            ),
            timeout=float(os.environ.get("NECESSARY_IMAGE_SEARCH_TIMEOUT", "120")),
        )

    return NecessaryRuntime(
        answer_without_tools=answer_without_tools,
        probe_full_video=probe_full_video,
        answers_match=answers_match,
        entities_match=entities_match,
        timestamp_contains_entity=timestamp_contains_entity,
        full_frame_image_search=full_frame_image_search,
    )


def get_runtime(args: Any) -> NecessaryRuntime:
    """Return the per-worker runtime expected by training integration."""

    runtime = getattr(args, "necessary_runtime", None)
    if runtime is None:
        runtime = create_runtime(args)
        args.necessary_runtime = runtime
    if not isinstance(runtime, NecessaryRuntime):
        raise TypeError("args.necessary_runtime must be a NecessaryRuntime")
    # Also satisfy rollout workers that use necessary.get_runtime() without args.
    configure_runtime(runtime)
    return runtime
