"""Six-tool video rollout environment implemented locally for AdaVDR."""

from __future__ import annotations

import json
import asyncio
import os
import math
import shutil
import subprocess
import re
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
cv2.setNumThreads(1)

def _open_video(path):
    return cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])

from adavdr.rollout.env import (
    DeepResearchEnv,
    _extract_ground_truth,
    _extract_question_from_sample,
    _format_tool_response,
    _sync_tool_config_to_env,
)
from adavdr.tools.prompt import system_prompt
from adavdr.tools import providers


def parse_seconds(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    fields = str(value).strip().split(":")
    if not fields or any(not field.replace(".", "", 1).isdigit() for field in fields):
        raise ValueError(f"invalid timestamp: {value!r}")
    seconds = 0.0
    for field in fields:
        seconds = seconds * 60 + float(field)
    return seconds


class AdaVDREnv(DeepResearchEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.video_path = ""
        self.last_frame = ""
        self.last_search_frame = ""
        self.last_search_cache_context: dict[str, Any] = {}
        self.trajectory_id = ""
        self.sample_id = "unknown"
        self.initial_video_summary: dict[str, Any] = {}

    def _append_rollout_record(self, record: dict[str, Any]) -> None:
        path = Path(self.work_dir) / "rollout_intermediate.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _reset_state(self, sample):
        metadata = getattr(sample, "metadata", None) or {}
        multimodal_inputs = getattr(sample, "multimodal_inputs", None) or {}
        images = [image for image in (multimodal_inputs.get("images") or []) if image is not None]
        videos = metadata.get("videos") or []
        if isinstance(videos, str):
            videos = [videos]
        self.video_path = str(metadata.get("video_path") or (videos[0] if videos else ""))
        self.last_frame = ""
        self.last_search_frame = ""
        self.last_search_cache_context = {}
        self.trajectory_id = uuid.uuid4().hex
        self.sample_id = str(metadata.get("sample_id") or metadata.get("id") or "unknown")
        self.initial_video_summary = self._video_sampling_summary()
        if images and sample is not None:
            question = str(metadata.get("question") or getattr(sample, "prompt", ""))
            content: list[dict[str, Any]] = [
                {"type": "text", "text": "The following are frames sampled from a video clip.\n"}
            ]
            for index, image in enumerate(images):
                content.append({"type": "text", "text": f"image_id: image_{index}\n"})
                content.append({"type": "image", "image": image})
            content.append({"type": "text", "text": f"\n\nQuestion: {question}"})
            metadata["raw_prompt"] = [{"role": "user", "content": content}]
            sample.metadata = metadata
        elif self.video_path and sample is not None:
            question = str(metadata.get("question") or getattr(sample, "prompt", ""))
            content: list[dict[str, Any]] = [
                {
                    "type": "video", "video": self.video_path,
                    "fps": float(getattr(self.args, "initial_fps", 2.0)),
                    "min_frames": int(getattr(self.args, "initial_min_frames", 4)),
                    "max_frames": int(getattr(self.args, "initial_max_frames", 256)),
                    "min_pixels": int(getattr(self.args, "initial_min_pixels", 32768)),
                    "max_pixels": int(getattr(self.args, "initial_max_pixels", 65536)),
                    "total_pixels": int(getattr(self.args, "initial_total_pixels", 16777216)),
                },
                {"type": "text", "text": f"Question: {question}"},
            ]
            metadata["raw_prompt"] = [{"role": "user", "content": content}]
            sample.metadata = metadata
        replacement = system_prompt()
        self.turn = 0
        self._messages_history.clear()
        self._tool_call_log.clear()
        self._consecutive_errors = 0
        self.question = _extract_question_from_sample(sample) if sample is not None else ""
        self._label = _extract_ground_truth(sample) if sample is not None else None
        raw_prompt = metadata.get("raw_prompt") or []
        observation = next(
            (item for item in raw_prompt if isinstance(item, dict) and item.get("role") == "user"),
            {"role": "user", "content": [{"type": "text", "text": self.question}]},
        )
        self._messages_history.extend([
            {"role": "system", "content": replacement}, observation,
        ])
        info = {
            "supported_tools": list(self.supported_tool_names),
            "num_images": len(images),
            "num_videos": 0 if images else (1 if self.video_path else 0),
            "has_label": self._label is not None,
        }
        self._append_rollout_record({
            "event": "reset", "time": time.time(), "sample_id": self.sample_id,
            "trajectory_id": self.trajectory_id, "video_path": self.video_path,
            "question": self.question, "system_prompt": replacement,
            "initial_sampling": {
                "representation": "native_video",
                "fps": float(getattr(self.args, "initial_fps", 2.0)),
                "min_frames": int(getattr(self.args, "initial_min_frames", 4)),
                "max_frames": int(getattr(self.args, "initial_max_frames", 256)),
                "min_pixels": int(getattr(self.args, "initial_min_pixels", 32768)),
                "max_pixels": int(getattr(self.args, "initial_max_pixels", 65536)),
                "total_pixels": int(getattr(self.args, "initial_total_pixels", 16777216)),
                **self.initial_video_summary,
            },
        })
        return observation, info, replacement

    def _video_sampling_summary(self) -> dict[str, Any]:
        """Record the expected native-video sampling plan used by Qwen."""
        if not Path(self.video_path).is_file():
            return {"actual_frames_expected": 0, "source_frame_indices_expected": []}
        capture = _open_video(self.video_path)
        frame_count = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        capture.release()
        target_fps = float(getattr(self.args, "initial_fps", 2.0))
        min_frames = int(getattr(self.args, "initial_min_frames", 4))
        max_frames = int(getattr(self.args, "initial_max_frames", 256))
        desired = frame_count * target_fps / fps if fps > 0 else max_frames
        count = min(frame_count, min(max_frames, max(min_frames, desired))) if frame_count else 0
        # Qwen/SGLang uses FRAME_FACTOR=2, floor_by_factor, then
        # np.linspace(..., dtype=np.int64).
        count = int(count) // 2 * 2
        indices = [int(index * (frame_count - 1) / max(1, count - 1)) for index in range(count)]
        return {
            "source_fps": fps, "total_source_frames": frame_count,
            "actual_frames_expected": count, "source_frame_indices_expected": indices,
            "timestamps_expected": [index / fps for index in indices] if fps > 0 else [],
        }

    def _extract_frame(self, second: float, label: str) -> str:
        if not Path(self.video_path).is_file():
            raise ValueError(f"video_path does not exist: {self.video_path!r}")
        output_dir = Path(self.work_dir) / re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(self.video_path).stem)
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / f"turn_{self.turn:02d}_{label}_{second:.3f}.jpg"
        temporary = output.with_name(output.stem + "." + uuid.uuid4().hex + ".jpg")
        try:
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                "-threads", "1", "-filter_threads", "1", "-ss", str(max(0.0,second)),
                "-i", self.video_path, "-frames:v", "1", "-threads", "1", "-q:v", "2", str(temporary)],
                check=True, timeout=60, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise ValueError(f"cannot decode video at {second:.3f}s")
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
        return str(output.resolve())

    def _extract_temporal_clip(self, start: float, end: float) -> tuple[str, dict[str, Any]]:
        if not Path(self.video_path).is_file():
            raise ValueError(f"video_path does not exist: {self.video_path!r}")
        capture = _open_video(self.video_path)
        source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        capture.release()
        duration = source_frames / source_fps if source_fps > 0 else 0.0
        if duration > 0:
            start = min(max(start, 0.0), max(duration - 0.5, 0.0))
            end = min(max(end, start + 0.5), duration)
        if end <= start:
            raise ValueError("temporal_span end must be after start")
        output_dir = Path(self.work_dir) / re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(self.video_path).stem)
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / f"turn_{self.turn:02d}_temporal_{start:.3f}_{end:.3f}.mp4"
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg is required for AdaVDR-aligned temporal_grounding")
        span_duration = end - start
        max_frames = int(getattr(self.args, "temporal_max_frames", 64))
        sample_rate = min(2.0, max_frames / span_duration)
        if span_duration < 2.0:
            video_filter = "tpad=stop_mode=clone:stop_duration=2,fps=2,setpts=N/(2*TB)"
        else:
            video_filter = f"fps={sample_rate:.12f},setpts=N/(2*TB)"
        subprocess.run([
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-threads", "1", "-filter_threads", "1", "-ss", f"{start:.6f}",
            "-i", self.video_path, "-t", f"{end - start:.6f}", "-an", "-c:v", "libx264",
            "-vf", video_filter,
            "-threads", "1", "-preset", "veryfast", "-crf", "20", str(output),
        ], check=True, timeout=180)
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("temporal clip extraction produced an empty file")
        requested = max(4, min(max_frames, math.ceil((end - start) * 2.0)))
        # Qwen video patches use an even frame factor.
        sampled_frames = max(4, min(max_frames, requested // 2 * 2))
        timestamps = ([start] if sampled_frames == 1 else [
            start + (end - start) * index / (sampled_frames - 1)
            for index in range(sampled_frames)
        ])
        return str(output.resolve()), {
            "timestamp_start": start, "timestamp_end": end, "sampling_fps": 2.0,
            "min_frames": 4, "max_frames": max_frames, "sampled_frame_count": sampled_frames,
            "sampled_timestamps": timestamps, "source_fps": source_fps,
        }

    async def _execute_tool_async(self, tool_call):
        name = str(tool_call.get("name", ""))
        arguments = tool_call.get("arguments") or {}
        if name == "temporal_grounding":
            span = arguments.get("temporal_span")
            if isinstance(span, str):
                # Models commonly serialize the schema example as a string
                # ("[00:00, 00:04]" or "00:00,00:04").  Normalize it to the
                # two-element representation accepted by the tool.
                normalized = span.strip().strip("[]")
                parts = [part.strip().strip("\"'") for part in normalized.split(",", 1)]
                if len(parts) == 2:
                    span = parts
            if not isinstance(span, list) or len(span) != 2:
                return {"error": "temporal_span must be [start, end]"}
            start, end = parse_seconds(span[0]), parse_seconds(span[1])
            if end < start:
                start, end = end, start
            clip_path, sampling = self._extract_temporal_clip(start, end)
            return {
                "result": json.dumps({"video_segment": {
                    "video_path": str(Path(self.video_path).resolve()), "clip_path": clip_path,
                    "temporal_target": arguments.get("temporal_target", ""), **sampling,
                }}, ensure_ascii=False),
                "video_path": clip_path, "sampling": sampling,
            }
        if name == "timestamp_grounding":
            second = parse_seconds(arguments.get("timestamp"))
            self.last_frame = self._extract_frame(second, "timestamp")
            self.last_search_frame = self.last_frame
            self.last_search_cache_context = {
                "video_path": str(Path(self.video_path).resolve()),
                "timestamp_seconds": second,
                "grounding": "timestamp",
            }
            return {"result": json.dumps({"timestamp": second}), "image_paths": [self.last_frame]}
        if name == "spatio_grounding":
            if not self.last_frame:
                timestamp = arguments.get("timestamp")
                if timestamp in (None, ""):
                    return {"error": "timestamp_grounding must be called first, or provide timestamp"}
                second = parse_seconds(timestamp)
                self.last_frame = self._extract_frame(second, "spatio_source")
                self.last_search_cache_context = {
                    "video_path": str(Path(self.video_path).resolve()),
                    "timestamp_seconds": second,
                    "grounding": "timestamp",
                }
            bbox = arguments.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                return {"error": "bbox must contain [x1, y1, x2, y2]"}
            image = cv2.imread(self.last_frame)
            height, width = image.shape[:2]
            x1, y1, x2, y2 = [float(item) for item in bbox]
            scale = 1000.0 if max(abs(item) for item in (x1, y1, x2, y2)) > 1 else 1.0
            xa, xb = sorted((max(0, round(x1 * width / scale)), min(width, round(x2 * width / scale))))
            ya, yb = sorted((max(0, round(y1 * height / scale)), min(height, round(y2 * height / scale))))
            if xb <= xa or yb <= ya:
                return {"error": "bbox is empty after clipping"}
            output = str(Path(self.last_frame).with_name(Path(self.last_frame).stem + "_crop.jpg"))
            if not cv2.imwrite(output, image[ya:yb, xa:xb]):
                return {"error": "failed to write crop"}
            # AdaVDR sends a 20%-padded entity crop to reverse image search.
            pad_x, pad_y = round((xb - xa) * 0.2), round((yb - ya) * 0.2)
            pxa, pxb = max(0, xa - pad_x), min(width, xb + pad_x)
            pya, pyb = max(0, ya - pad_y), min(height, yb + pad_y)
            search_output = str(Path(output).with_name(Path(output).stem + "_pad20.jpg"))
            if not cv2.imwrite(search_output, image[pya:pyb, pxa:pxb]):
                return {"error": "failed to write padded search crop"}
            self.last_frame = output
            self.last_search_frame = search_output
            self.last_search_cache_context = {
                **self.last_search_cache_context,
                "video_path": str(Path(self.video_path).resolve()),
                "pixel_bbox": [xa, ya, xb, yb],
                "grounding": "spatio",
            }
            return {"result": json.dumps({"pixel_bbox": [xa, ya, xb, yb]}), "image_paths": [output]}
        if name == "web_search":
            result = await asyncio.to_thread(providers.web_search, str(arguments.get("query", "")))
            return {"result": providers.format_web_results(result.get("search_results", [])),
                    "provider": result.get("provider")}
        if name == "visit_page":
            result = await asyncio.to_thread(
                providers.visit_page, str(arguments.get("url", "")), str(arguments.get("query", ""))
            )
            page = result.get("webpage", {})
            return {"result": f"Page title: {page.get('title', '')}\n\n{page.get('content', '')}",
                    "provider": result.get("provider")}
        if name == "image_search":
            visual_query = str(arguments.get("visual_query", "")).strip()
            if not visual_query:
                return {"error": "image_search requires visual_query"}
            if not self.last_search_frame:
                return {"error": "visual_grounding_required: call timestamp_grounding or spatio_grounding before image_search"}
            result = await asyncio.to_thread(
                providers.image_search,
                self.last_search_frame,
                self.work_dir,
                visual_query,
                10,
                self.last_search_cache_context,
            )
            items = result.get("image_search_result", {}).get("image_search_results", [])
            return {"result": providers.format_image_results(items),
                    "provider": result.get("provider"), "image_paths": [self.last_search_frame]}
        return {"error": f"unknown tool: {name}"}

    async def step_async(self, response_text):
        observation, reward, done, info = await super().step_async(response_text)
        video_path = (info.get("tool_result") or {}).get("video_path")
        if video_path:
            result = str((info.get("tool_result") or {}).get("result", ""))
            observation["obs_str"] = [
                {"type": "video", "video": video_path, "fps": 2.0,
                 "min_frames": 4,
                 "max_frames": int(getattr(self.args, "temporal_max_frames", 64)),
                 "min_pixels": 3584,
                 "max_pixels": 401408, "total_pixels": 9633792},
                {"type": "text", "text": _format_tool_response(result)},
            ]
        paths = (info.get("tool_result") or {}).get("image_paths") or []
        if paths:
            result = str((info.get("tool_result") or {}).get("result", ""))
            content = [{"type": "text", "text": _format_tool_response(result)}]
            content.extend({"type": "image", "image": path} for path in paths)
            observation["obs_str"] = content
        self._append_rollout_record({
            "event": "turn", "time": time.time(), "sample_id": self.sample_id,
            "trajectory_id": self.trajectory_id, "turn": self.turn,
            "assistant_response": response_text, "tool_call": info.get("tool_call"),
            "tool_result": info.get("tool_result"), "final_answer": info.get("final_answer"),
            "reward": reward, "done": done, "observation": observation,
        })
        return observation, reward, done, info


def build_env(sample=None, args=None, **_kwargs):
    # Keep tool initialization identical to the evaluation environment: tool
    # settings loaded from the custom YAML must be exposed to the lazily
    # constructed search/visit/image-search clients before the env is built.
    _sync_tool_config_to_env(args)
    for attr, env_name in {
        "ydc_api_key": "YDC_API_KEY", "serper_api_key": "SERPER_API_KEY",
        "serpapi_api_key": "SERPAPI_API_KEY", "oss_bucket": "OSS_BUCKET",
        "oss_public_base_url": "OSS_PUBLIC_BASE_URL", "oss_prefix": "OSS_PREFIX",
    }.items():
        value = getattr(args, attr, None)
        if value is not None:
            os.environ[env_name] = str(value)
    supported = getattr(args, "supported_tools", "")
    if isinstance(supported, str):
        supported = [item.strip() for item in supported.split(",") if item.strip()]
    return AdaVDREnv(
        args=args,
        sample=sample,
        max_turns=int(getattr(args, "max_turns", 12)),
        work_dir=getattr(args, "vlm_rollout_work_dir", "/tmp/adavdr_rollout"),
        supported_tool_names=supported,
    )
