"""CPU checks for the published data format, tool schemas, and training entry points."""

import importlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]


def example_row(video):
    segment = {"entity_index": 0, "steps": [1, 2], "source_tool": "image_search"}
    return {
        "sample_id": "case_1",
        "video_path": str(video),
        "messages": [{"role": "user", "content": "What changes?"}],
        "question": "What changes?",
        "solution": "brightness",
        "expected_entities": [{"canonical": "screen"}],
        "necessary_probe": {
            "schema_version": 2,
            "knowledge_query": "What changes in the display?",
            "expected_answer": "brightness",
            "reference_segments": [segment],
            "visual_probes": [{
                "entity_index": 0,
                "aliases": [],
                "canonical": "screen",
                "visual_description": "screen",
                "reference_segment": segment,
            }],
        },
    }


def dry_run(stage, env):
    command = ROOT / stage / "scripts/train.sh"
    output = subprocess.check_output(["bash", str(command), "--dry-run"], env=env, text=True)
    return shlex.split(output)


def test_preprocessing_and_launchers(tmp_path):
    video = tmp_path / "fixture.avi"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 4.0, (64, 64))
    assert out.isOpened()
    for frame in range(8):
        out.write(np.full((64, 64, 3), frame * 24, dtype=np.uint8))
    out.release()
    entry = example_row(video)
    raw = tmp_path / "train.jsonl"
    raw.write_text(json.dumps(entry) + "\n")
    work = tmp_path / "run with spaces"
    env = dict(
        PATH=os.environ["PATH"],
        HOME=str(tmp_path),
        PYTHONPATH=os.environ.get("PYTHONPATH", ""),
        SLIME_PYTHON=sys.executable,
        SLIME_TRAIN_DATA=str(raw),
        SLIME_PREPROCESS_WORKERS="1",
        RUN_DIR=str(work),
        SLIME_JUDGE_URL="http://localhost:8765",
    )
    subprocess.run(["bash", str(ROOT / "rl/scripts/preprocess.sh")], check=True, env=env)
    cfg = yaml.safe_load((work / "rollout.yaml").read_text())
    processed = work / "data/preprocessed.jsonl"
    row = json.loads(processed.read_text())
    assert len(row["images"]) == 4 and all(Path(f).is_file() for f in row["images"])
    assert {tool["function"]["name"] for tool in row["tools"]} == set(cfg["supported_tools"].split(","))
    assert cfg["judge_url"] == env["SLIME_JUDGE_URL"]
    assert row["metadata"]["necessary_probe"] == entry["necessary_probe"]
    assert callable(importlib.import_module(cfg["rollout_interaction_env_path"]).build_env)

    cmd = dry_run("rl", env)
    for key, value in {
        "--actor-num-nodes": "2",
        "--actor-num-gpus-per-node": "8",
        "--global-batch-size": "64",
        "--num-rollout": "1000",
        "--max-tokens-per-gpu": "4096",
        "--train-backend": "megatron",
        "--rollout-max-response-len": "6144",
        "--prompt-data": str(processed),
    }.items():
        assert cmd[cmd.index(key) + 1] == value
    assert Path(cmd[cmd.index("--hf-checkpoint") + 1]).resolve() == ROOT / "sft/ckpt"
    for key in ("--custom-generate-function-path", "--custom-rollout-log-function-path",
                "--custom-advantage-function-path", "--custom-reward-post-process-path",
                "--dynamic-sampling-filter-path"):
        module, name = cmd[cmd.index(key) + 1].rsplit(".", 1)
        assert callable(getattr(importlib.import_module(module), name))

    native = dry_run("rl", dict(env, SLIME_LOAD_PATH="/shared/megatron"))
    cmd[cmd.index("--load") + 1] = "/shared/megatron"
    assert cmd == native

    paths = [str(raw), str(work / "b.jsonl")]
    sft = dry_run("sft", dict(env, DATASET_PATHS=":".join(paths)))
    assert sft[sft.index("--dataset") + 1:sft.index("--dataset") + 3] == paths
    for key, value in [("--lora_rank", "8"), ("--lora_alpha", "32"), ("--num_train_epochs", "5"),
                       ("--max_length", "131072"), ("--gradient_accumulation_steps", "8")]:
        assert sft[sft.index(key) + 1] == value
