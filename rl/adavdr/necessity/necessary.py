"""Online tool-necessity probes for AdaVDR.

All expensive model/tool operations are injected callables.  This keeps this
module independent of a particular rollout backend and makes it straightforward
to test.  Callables may be synchronous or asynchronous.

Group results are cached by ``(iteration_key, group_key, probe_key)``.  A probe
key identifies one entity/visual segment (for example entity id + source step).
The iteration key
must identify the current policy/model version; therefore results can be shared
by the eight rollouts in a GRPO group but can never be silently reused after a
model update.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Hashable, Mapping


MaybeAsync = Any | Awaitable[Any]
_DEFAULT_RUNTIME: "NecessaryRuntime | None" = None


def _debug_trace(event: Mapping[str, Any]) -> None:
    path = os.environ.get("NECESSARY_DEBUG_LOG") or os.environ.get("NASA_GRPO_DEBUG_TRACE_LOG")
    if not path and os.environ.get("NASA_GRPO_AUDIT_LOG"):
        path = str(Path(os.environ["NASA_GRPO_AUDIT_LOG"]).with_name("debug_trace.jsonl"))
    if not path:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    safe = {"time": time.time()}
    for key, value in dict(event).items():
        if key in {"prompt", "answer", "search_result", "api_key", "headers"}:
            continue
        safe[key] = str(value)[:500] if key == "error" else value
    fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o640)
    try:
        os.write(fd, (json.dumps(safe, ensure_ascii=False, default=str) + "\n").encode())
    finally:
        os.close(fd)


def configure_runtime(runtime: "NecessaryRuntime") -> None:
    """Register the process-local runtime used by rollout workers."""
    global _DEFAULT_RUNTIME
    _DEFAULT_RUNTIME = runtime


def get_runtime() -> "NecessaryRuntime | None":
    return _DEFAULT_RUNTIME


@dataclass(frozen=True)
class GroupNecessity:
    """Necessity shared by every rollout in one prompt/video group."""

    web_search: bool
    visit_page: bool
    image_search: bool
    temporal_grounding: bool
    predicted_entity: str
    predicted_timestamp: float | None
    web_answer: str
    timestamp_contains_entity: bool | None

    def to_dict(self) -> dict[str, Any]:
        # timestamp_grounding deliberately has no independent necessity label.
        return asdict(self)


@dataclass(frozen=True)
class SpatioNecessity:
    """Per-rollout spatio result; skipped means spatio was not called."""

    spatio_grounding: bool | None
    status: str
    candidate_timestamp: float | None
    full_frame_search_result: Any = None
    full_frame_found_entity: bool | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_necessity_metadata(
    group: GroupNecessity,
    spatio: SpatioNecessity,
    *,
    probe_key: Hashable | None = None,
    existing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the dictionary consumed as ``sample.metadata['necessity']``.

    The first four values are group-level. ``spatio_grounding``, ``spatio_used``,
    and ``spatio_status`` are rollout-level and are written only after a visual
    necessity probe. ``spatio_grounding`` remains ``None`` when the rollout did
    not call spatio. Timestamp grounding has no separate label; training assigns
    it the image-search necessity weight.
    """

    entry: dict[str, Any] = {
        "web_search": group.web_search,
        "visit_page": group.visit_page,
        "image_search": group.image_search,
        "temporal_grounding": group.temporal_grounding,
        "spatio_grounding": spatio.spatio_grounding,
        "spatio_used": spatio.status != "skipped",
        "spatio_status": spatio.status,
    }
    if probe_key is None and existing is None:
        return entry

    metadata = dict(existing or {})
    probes = dict(metadata.get("probes") or {})
    probes[str(probe_key if probe_key is not None else "__default__")] = entry
    metadata["probes"] = probes
    return metadata


def parse_timestamp(value: Any) -> float | None:
    """Parse seconds, MM:SS, or HH:MM:SS (adapted from filter_necessary)."""

    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if float(value) >= 0 else None
    text = str(value or "").strip()
    if not text:
        return None
    try:
        seconds = float(text)
        return seconds if seconds >= 0 else None
    except ValueError:
        pass
    try:
        parts = [float(part) for part in text.split(":")]
    except ValueError:
        return None
    if len(parts) == 2:
        seconds = parts[0] * 60 + parts[1]
    elif len(parts) == 3:
        seconds = parts[0] * 3600 + parts[1] * 60 + parts[2]
    else:
        return None
    return seconds if seconds >= 0 else None


async def _resolve(value: MaybeAsync) -> Any:
    return await value if inspect.isawaitable(value) else value


@dataclass(frozen=True)
class WebNecessity:
    necessary: bool
    answer: str


@dataclass(frozen=True)
class VisualNecessity:
    image_search: bool
    temporal_grounding: bool
    predicted_entity: str
    predicted_timestamp: float | None
    timestamp_contains_entity: bool | None


class NecessaryRuntime:
    """Run and single-flight-cache online necessity probes.

    Parameters are dependency-injected adapters:

    * ``answer_without_tools(question) -> str``
    * ``probe_full_video(video, visual_description) -> {entity, timestamp}``
    * ``answers_match(answer, expected_answer) -> bool``
    * ``entities_match(candidate, canonical, aliases) -> bool``
    * ``timestamp_contains_entity(video, timestamp, canonical, aliases,
      visual_description) -> bool``
    * ``full_frame_image_search(video, timestamp) -> Any``

    The final adapter is only used by the rollout-level spatio check.
    """

    def __init__(
        self,
        *,
        answer_without_tools: Callable[[str], MaybeAsync],
        probe_full_video: Callable[[Any, str], MaybeAsync],
        answers_match: Callable[[str, str], MaybeAsync],
        entities_match: Callable[[Any, str, tuple[str, ...]], MaybeAsync],
        timestamp_contains_entity: Callable[
            [Any, float, str, tuple[str, ...], str], MaybeAsync
        ],
        full_frame_image_search: Callable[[Any, float], MaybeAsync],
    ) -> None:
        self.answer_without_tools = answer_without_tools
        self.probe_full_video = probe_full_video
        self.answers_match = answers_match
        self.entities_match = entities_match
        self.timestamp_contains_entity = timestamp_contains_entity
        self.full_frame_image_search = full_frame_image_search
        self._web_cache: dict[tuple[Hashable, Hashable], WebNecessity] = {}
        self._web_inflight: dict[
            tuple[Hashable, Hashable], asyncio.Task[WebNecessity]
        ] = {}
        self._visual_cache: dict[
            tuple[Hashable, Hashable, Hashable], VisualNecessity
        ] = {}
        self._visual_inflight: dict[
            tuple[Hashable, Hashable, Hashable], asyncio.Task[VisualNecessity]
        ] = {}
        self._spatio_cache: dict[tuple[Any, ...], SpatioNecessity] = {}
        self._spatio_inflight: dict[tuple[Any, ...], asyncio.Task[SpatioNecessity]] = {}
        self._lock = asyncio.Lock()

    async def cancel_inflight(self) -> int:
        """Cancel and join every probe task before rollout engines are offloaded."""
        async with self._lock:
            tasks = set(self._web_inflight.values())
            tasks.update(self._visual_inflight.values())
            tasks.update(self._spatio_inflight.values())
            self._web_inflight.clear()
            self._visual_inflight.clear()
            self._spatio_inflight.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        _debug_trace({"event": "necessary_inflight_drained", "task_count": len(tasks)})
        return len(tasks)

    async def get_group_necessity(
        self,
        *,
        iteration_key: Hashable,
        group_key: Hashable,
        probe_key: Hashable,
        knowledge_query: str,
        expected_answer: str,
        video: Any,
        visual_description: str,
        canonical_entity: str,
        aliases: tuple[str, ...] | list[str] = (),
    ) -> GroupNecessity:
        """Judge one entity/segment once and share it within a rollout group.

        Concurrent callers for the same iteration/group/probe await one task.
        ``iteration_key`` is required so a new policy version cannot hit an old
        model's cached judgement.
        """

        if iteration_key is None or group_key is None or probe_key is None:
            raise ValueError("necessity probe requires iteration_key, group_key, and entity probe_key")
        if not str(knowledge_query or "").strip() or not str(expected_answer or "").strip():
            raise ValueError("necessity probe requires knowledge_query and expected_answer")
        if video is None or not str(visual_description or "").strip():
            raise ValueError("visual necessity probe requires video and visual_description")
        if not str(canonical_entity or "").strip():
            raise ValueError("visual necessity probe requires canonical_entity")

        web, visual = await asyncio.gather(
            self.get_web_necessity(
                iteration_key=iteration_key,
                group_key=group_key,
                knowledge_query=knowledge_query,
                expected_answer=expected_answer,
            ),
            self.get_visual_necessity(
                iteration_key=iteration_key,
                group_key=group_key,
                probe_key=probe_key,
                video=video,
                visual_description=visual_description,
                canonical_entity=canonical_entity,
                aliases=tuple(aliases),
            ),
        )
        return GroupNecessity(
            web_search=web.necessary,
            visit_page=web.necessary,
            image_search=visual.image_search,
            temporal_grounding=visual.temporal_grounding,
            predicted_entity=visual.predicted_entity,
            predicted_timestamp=visual.predicted_timestamp,
            web_answer=web.answer,
            timestamp_contains_entity=visual.timestamp_contains_entity,
        )

    async def get_web_necessity(
        self, *, iteration_key: Hashable, group_key: Hashable,
        knowledge_query: str, expected_answer: str,
    ) -> WebNecessity:
        """Run the sample-level Web probe once per iteration/group."""
        started = time.monotonic()
        key = (iteration_key, group_key)
        async with self._lock:
            cached = self._web_cache.get(key)
            if cached is not None:
                _debug_trace({"event": "necessary_web", "iteration": iteration_key,
                              "group": group_key, "cache": "hit"})
                return cached
            task = self._web_inflight.get(key)
            if task is None:
                _debug_trace({"event": "necessary_web", "iteration": iteration_key,
                              "group": group_key, "cache": "actual_call"})
                task = asyncio.create_task(self._probe_web(knowledge_query, expected_answer))
                self._web_inflight[key] = task
            else:
                _debug_trace({"event": "necessary_web", "iteration": iteration_key,
                              "group": group_key, "cache": "inflight_hit"})
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _debug_trace({"event": "necessary_web_error", "iteration": iteration_key,
                          "group": group_key, "duration_ms": round((time.monotonic() - started) * 1000, 1),
                          "error": f"{type(exc).__name__}: {exc}"})
            async with self._lock:
                if self._web_inflight.get(key) is task:
                    self._web_inflight.pop(key, None)
            raise
        async with self._lock:
            self._web_cache[key] = result
            if self._web_inflight.get(key) is task:
                self._web_inflight.pop(key, None)
        _debug_trace({"event": "necessary_web_result", "iteration": iteration_key,
                      "group": group_key, "necessary": result.necessary,
                      "duration_ms": round((time.monotonic() - started) * 1000, 1)})
        return result

    async def _probe_web(self, knowledge_query: str, expected_answer: str) -> WebNecessity:
        answer = str(await _resolve(self.answer_without_tools(knowledge_query)) or "")
        known = bool(await _resolve(self.answers_match(answer, expected_answer)))
        return WebNecessity(necessary=not known, answer=answer)

    async def get_visual_necessity(
        self,
        *,
        iteration_key: Hashable,
        group_key: Hashable,
        probe_key: Hashable,
        video: Any,
        visual_description: str,
        canonical_entity: str,
        aliases: tuple[str, ...],
    ) -> VisualNecessity:
        """Run one entity/segment video probe once per iteration/group/probe."""
        started = time.monotonic()
        key = (iteration_key, group_key, probe_key)
        async with self._lock:
            cached = self._visual_cache.get(key)
            if cached is not None:
                _debug_trace({"event": "necessary_visual", "iteration": iteration_key,
                              "group": group_key, "probe_key": probe_key, "cache": "hit"})
                return cached
            task = self._visual_inflight.get(key)
            if task is None:
                _debug_trace({"event": "necessary_visual", "iteration": iteration_key,
                              "group": group_key, "probe_key": probe_key,
                              "cache": "actual_call"})
                task = asyncio.create_task(self._probe_visual(
                    video, visual_description, canonical_entity, aliases
                ))
                self._visual_inflight[key] = task
            else:
                _debug_trace({"event": "necessary_visual", "iteration": iteration_key,
                              "group": group_key, "probe_key": probe_key,
                              "cache": "inflight_hit"})
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _debug_trace({"event": "necessary_visual_error", "iteration": iteration_key,
                          "group": group_key, "probe_key": probe_key,
                          "duration_ms": round((time.monotonic() - started) * 1000, 1),
                          "error": f"{type(exc).__name__}: {exc}"})
            async with self._lock:
                if self._visual_inflight.get(key) is task:
                    self._visual_inflight.pop(key, None)
            raise
        async with self._lock:
            self._visual_cache[key] = result
            if self._visual_inflight.get(key) is task:
                self._visual_inflight.pop(key, None)
        _debug_trace({"event": "necessary_visual_result", "iteration": iteration_key,
                      "group": group_key, "probe_key": probe_key,
                      "image_search": result.image_search,
                      "temporal_grounding": result.temporal_grounding,
                      "timestamp_valid": result.predicted_timestamp is not None,
                      "duration_ms": round((time.monotonic() - started) * 1000, 1)})
        return result

    async def _probe_visual(
        self, video: Any, visual_description: str,
        canonical_entity: str, aliases: tuple[str, ...],
    ) -> VisualNecessity:
        video_result = await _resolve(self.probe_full_video(video, visual_description))
        if not isinstance(video_result, Mapping):
            raise ValueError("full-video probe must return a mapping")
        if "entity" not in video_result or "timestamp" not in video_result:
            raise ValueError("full-video probe must contain entity and timestamp")
        raw_timestamp = video_result["timestamp"]
        if raw_timestamp is not None and parse_timestamp(raw_timestamp) is None:
            raise ValueError("full-video probe returned an invalid timestamp")
        predicted_entity = str(video_result.get("entity") or "").strip()
        image_known = bool(
            await _resolve(
                self.entities_match(predicted_entity, canonical_entity, aliases)
            )
        )
        timestamp = parse_timestamp(video_result.get("timestamp"))

        if image_known:
            # Grounding only serves image search, so all grounding is unnecessary.
            contains: bool | None = None
            temporal_necessary = False
        elif timestamp is None:
            contains = False
            temporal_necessary = True
        else:
            contains = bool(
                await _resolve(
                    self.timestamp_contains_entity(
                        video,
                        timestamp,
                        canonical_entity,
                        aliases,
                        visual_description,
                    )
                )
            )
            temporal_necessary = not contains

        return VisualNecessity(
            image_search=not image_known,
            temporal_grounding=temporal_necessary,
            predicted_entity=predicted_entity,
            predicted_timestamp=timestamp,
            timestamp_contains_entity=contains,
        )

    async def judge_spatio(
        self,
        *,
        spatio_used: bool,
        image_search_necessary: bool,
        video: Any,
        candidate_timestamp: Any,
        canonical_entity: str,
        aliases: tuple[str, ...] | list[str] = (),
        iteration_key: Hashable | None = None,
        group_key: Hashable | None = None,
        probe_key: Hashable | None = None,
        sample_id: Hashable | None = None,
        normalized_bbox: Any = None,
    ) -> SpatioNecessity:
        """Judge spatio per rollout, only if that rollout actually used it."""

        started = time.monotonic()
        trace_key = {"iteration": iteration_key, "group": group_key, "probe_key": probe_key}
        timestamp = parse_timestamp(candidate_timestamp)
        if not spatio_used:
            _debug_trace({"event": "necessary_spatio", **trace_key, "status": "skipped", "duration_ms": 0})
            return SpatioNecessity(
                spatio_grounding=None,
                status="skipped",
                candidate_timestamp=timestamp,
                reason="rollout did not call spatio_grounding",
            )
        if not image_search_necessary:
            _debug_trace({"event": "necessary_spatio", **trace_key, "status": "inherited_unnecessary",
                          "necessary": False, "duration_ms": 0})
            return SpatioNecessity(
                spatio_grounding=False,
                status="inherited_unnecessary",
                candidate_timestamp=timestamp,
                reason="image_search is unnecessary",
            )
        if timestamp is None:
            _debug_trace({"event": "necessary_spatio", **trace_key, "status": "judged",
                          "necessary": True, "reason_code": "invalid_timestamp", "duration_ms": 0})
            return SpatioNecessity(
                spatio_grounding=True,
                status="judged",
                candidate_timestamp=None,
                full_frame_found_entity=False,
                reason="missing or invalid candidate timestamp",
            )

        if iteration_key is None or sample_id is None or probe_key is None:
            raise ValueError("spatio probe requires iteration_key, sample_id, and probe_key")
        bbox_key = _normalize_bbox_key(normalized_bbox)
        key = (iteration_key, sample_id, probe_key, round(timestamp, 3), bbox_key)
        async with self._lock:
            cached = self._spatio_cache.get(key)
            if cached is not None:
                _debug_trace({"event": "necessary_spatio", **trace_key, "cache": "hit"})
                return cached
            task = self._spatio_inflight.get(key)
            if task is None:
                task = asyncio.create_task(self._probe_spatio(
                    video, timestamp, canonical_entity, tuple(aliases)
                ))
                self._spatio_inflight[key] = task
                cache_status = "actual_call"
            else:
                cache_status = "inflight_hit"
        _debug_trace({"event": "necessary_spatio", **trace_key, "cache": cache_status})
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            async with self._lock:
                if self._spatio_inflight.get(key) is task:
                    self._spatio_inflight.pop(key, None)
            _debug_trace({"event": "necessary_spatio_error", **trace_key,
                          "duration_ms": round((time.monotonic() - started) * 1000, 1),
                          "error": f"{type(exc).__name__}: {exc}"})
            raise
        async with self._lock:
            self._spatio_cache[key] = result
            if self._spatio_inflight.get(key) is task:
                self._spatio_inflight.pop(key, None)
        _debug_trace({"event": "necessary_spatio", **trace_key, "status": "judged",
                      "necessary": result.spatio_grounding,
                      "duration_ms": round((time.monotonic() - started) * 1000, 1)})
        return result

    async def _probe_spatio(
        self, video: Any, timestamp: float, canonical_entity: str, aliases: tuple[str, ...]
    ) -> SpatioNecessity:
        search_result = await _resolve(self.full_frame_image_search(video, timestamp))
        found = bool(await _resolve(self.entities_match(search_result, canonical_entity, aliases)))
        return SpatioNecessity(
            spatio_grounding=not found,
            status="judged",
            candidate_timestamp=timestamp,
            full_frame_search_result=search_result,
            full_frame_found_entity=found,
            reason=("full-frame image search found the entity" if found
                    else "full-frame image search did not find the entity"),
        )

    async def clear_iteration(self, iteration_key: Hashable) -> None:
        """Drop completed judgements after an iteration/model version ends."""

        async with self._lock:
            for cache in (self._web_cache, self._visual_cache, self._spatio_cache):
                for key in [key for key in cache if key[0] == iteration_key]:
                    cache.pop(key, None)

    async def clear_all(self) -> None:
        """Drop all completed judgements (in-flight probes are not cancelled)."""

        async with self._lock:
            self._web_cache.clear()
            self._visual_cache.clear()
            self._spatio_cache.clear()


def _normalize_bbox_key(value: Any) -> tuple[float, ...] | None:
    """Return a stable, hashable bbox key; missing bbox remains explicit."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("normalized_bbox must contain exactly four coordinates")
    try:
        coords = tuple(round(float(item), 6) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValueError("normalized_bbox coordinates must be numeric") from exc
    if any(item < 0.0 or item > 1.0 for item in coords):
        raise ValueError("normalized_bbox coordinates must be in [0, 1]")
    if coords[0] >= coords[2] or coords[1] >= coords[3]:
        raise ValueError("normalized_bbox must have positive area")
    return coords
