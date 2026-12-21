"""Convert AdaVDR native-video JSONL to 256-frame image-based Slime inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import json
from pathlib import Path

import cv2


@cache
def load_tool_schemas() -> list[dict]:
    """Use the six tool schemas included with this release."""
    return json.loads(Path(__file__).with_name("tools.json").read_text(encoding="utf-8"))


def sample_frames(video, output_dir, fps, min_frames, max_frames, min_pixels, max_pixels, total_pixels):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    duration = total / source_fps if source_fps > 0 else 0.0
    count = max(min_frames, min(max_frames, round(duration * fps)))
    target_pixels = max(min_pixels, min(max_pixels, total_pixels // count))
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for index in range(count):
        frame_index = round((total - 1) * index / max(1, count - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok:
            continue
        pixels = frame.shape[0] * frame.shape[1]
        if pixels > target_pixels:
            scale = (target_pixels / pixels) ** 0.5
            frame = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        path = output_dir / f"initial_{index:03d}.jpg"
        if not cv2.imwrite(str(path), frame):
            raise RuntimeError(f"cannot write frame: {path}")
        paths.append(str(path.resolve()))
    cap.release()
    if not paths:
        raise RuntimeError(f"no frames decoded: {video}")
    return paths


def convert_sample(task):
    index, line, frame_dir, fps, min_frames, max_frames, min_pixels, max_pixels, total_pixels = task
    row = json.loads(line)
    sample_id = str(row.get("sample_id") or f"sample_{index:06d}")
    video = str(row.get("video_path") or (row.get("videos") or [""])[0])
    if sample_id in (".", "..") or Path(sample_id).name != sample_id:
        raise ValueError("sample_id must be a single directory name")
    frames = sample_frames(
        video,
        Path(frame_dir) / sample_id,
        fps,
        min_frames,
        max_frames,
        min_pixels,
        max_pixels,
        total_pixels,
    )
    messages = list(row["messages"])
    user = dict(messages[-1])
    frame_prompt = "\n".join(f"image_id: image_{i}\n<image>" for i in range(len(frames)))
    user["content"] = f"Uniformly sampled frames from the video follow.\n{frame_prompt}\n\nQuestion: {row['question']}"
    messages[-1] = user
    tools = row.get("tools") or load_tool_schemas()
    return {
        "messages": messages,
        "solution": row["solution"],
        "images": frames,
        "tools": tools,
        "metadata": {k: row.get(k) for k in (
            "question", "video_path", "sample_id", "split", "source_setting",
            "expected_entities", "evidence_entities", "core_clues", "entity_label_source",
            "necessary_probe",
        ) if row.get(k) is not None},
    }


def convert_sample_safe(task):
    """Keep one corrupt video from aborting the full parallel preprocessing run."""
    try:
        return convert_sample(task), None
    except Exception as exc:
        index, line, *_ = task
        try:
            row = json.loads(line)
        except Exception:
            row = {}
        return None, {
            "index": index,
            "sample_id": row.get("sample_id"),
            "video_path": row.get("video_path") or (row.get("videos") or [None])[0],
            "error": f"{type(exc).__name__}: {exc}",
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frame-dir", required=True)
    parser.add_argument("--fps", type=float, default=2)
    parser.add_argument("--min-frames", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=256)
    parser.add_argument("--min-pixels", type=int, default=32768)
    parser.add_argument("--max-pixels", type=int, default=65536)
    parser.add_argument("--total-pixels", type=int, default=16777216)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    errors_output = output.with_suffix(output.suffix + ".errors.jsonl")
    frame_root = Path(args.frame_dir)
    with open(args.input, encoding="utf-8") as src:
        tasks = [
            (index, line, str(frame_root), args.fps, args.min_frames, args.max_frames, args.min_pixels, args.max_pixels, args.total_pixels)
            for index, line in enumerate(src)
        ]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            converted_rows = pool.map(convert_sample_safe, tasks)
            with output.open("w", encoding="utf-8") as dst, errors_output.open("w", encoding="utf-8") as err_dst:
                for converted, error in converted_rows:
                    if error is not None:
                        err_dst.write(json.dumps(error, ensure_ascii=False) + "\n")
                        err_dst.flush()
                        continue
                    dst.write(json.dumps(converted, ensure_ascii=False) + "\n")
                    dst.flush()
    else:
        with output.open("w", encoding="utf-8") as dst, errors_output.open("w", encoding="utf-8") as err_dst:
            for task in tasks:
                converted, error = convert_sample_safe(task)
                if error is not None:
                    err_dst.write(json.dumps(error, ensure_ascii=False) + "\n")
                    err_dst.flush()
                    continue
                dst.write(json.dumps(converted, ensure_ascii=False) + "\n")
                dst.flush()


if __name__ == "__main__":
    main()
