#!/usr/bin/env python3
"""Fail fast when a NASA-GRPO dataset contains unusable clue metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def metadata(row: dict[str, Any]) -> dict[str, Any]:
    nested = row.get("metadata")
    return nested if isinstance(nested, dict) else row


def usable_clues(row: dict[str, Any]) -> list[dict[str, Any]]:
    meta = metadata(row)
    clues = meta.get("core_clues") or meta.get("evidence_entities") or meta.get("expected_entities") or []
    return [
        clue for clue in clues
        if isinstance(clue, dict)
        and not clue.get("given_in_question")
        and (clue.get("canonical") or clue.get("name"))
    ]


def validate_necessary_probe(row: dict[str, Any]) -> list[str]:
    """Validate the version-2 necessity schema without inventing defaults."""
    meta = metadata(row)
    probe = meta.get("necessary_probe")
    errors: list[str] = []
    if not isinstance(probe, dict) or probe.get("schema_version") != 2:
        return ["missing necessary_probe schema_version=2"]
    for key in ("knowledge_query", "expected_answer"):
        if not isinstance(probe.get(key), str) or not probe[key].strip():
            errors.append(f"missing {key}")
    visual = probe.get("visual_probes")
    refs = probe.get("reference_segments")
    if not isinstance(visual, list) or not visual:
        errors.append("missing visual_probes")
        visual = []
    if not isinstance(refs, list) or not refs:
        errors.append("missing reference_segments")
        refs = []
    indices: set[int] = set()
    ref_indices = {item.get("entity_index") for item in refs if isinstance(item, dict)}
    for item in visual:
        if not isinstance(item, dict):
            errors.append("malformed visual_probe")
            continue
        index = item.get("entity_index")
        if not isinstance(index, int) or index < 0 or index in indices:
            errors.append("invalid or duplicate entity_index")
        else:
            indices.add(index)
        if not isinstance(item.get("canonical"), str) or not item["canonical"].strip():
            errors.append("missing canonical")
        aliases = item.get("aliases")
        if not isinstance(aliases, list) or any(not isinstance(x, str) or not x.strip() for x in aliases):
            errors.append("malformed aliases")
        if not isinstance(item.get("visual_description"), str) or not item["visual_description"].strip():
            errors.append("missing visual_description")
        if not isinstance(item.get("reference_segment"), dict) or index not in ref_indices:
            errors.append("missing reference segment")
    video = meta.get("video_path") or (row.get("videos") or [None])[0]
    if not isinstance(video, str) or not video or not Path(video).is_file():
        errors.append("invalid video path")
    return errors


def validate(path: Path) -> list[str]:
    total = 0
    invalid: list[tuple[int, str, str]] = []
    sample_ids: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            meta = metadata(row)
            sample_id = str(meta.get("sample_id") or "<missing sample_id>")
            sample_ids.append(sample_id)
            if not usable_clues(row):
                invalid.append((line_number, sample_id, "without usable clues"))
            invalid.extend((line_number, sample_id, reason) for reason in validate_necessary_probe(row))
    if not total:
        raise RuntimeError(f"NASA-GRPO dataset is empty: {path}")
    if invalid:
        preview = ", ".join(f"line {line}: {sample_id}: {reason}" for line, sample_id, reason in invalid[:10])
        raise RuntimeError(
            f"AdaVDR dataset has {len(invalid)} validation errors in {total} rows: {path}; {preview}"
        )
    print(f"[nasa_grpo-preflight] valid={total}/{total} path={path}")
    return sample_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    id_lists = [validate(path) for path in args.paths]
    if len(id_lists) == 2 and id_lists[0] != id_lists[1]:
        raise RuntimeError("AdaVDR raw/preprocessed row order or sample_id mismatch")


if __name__ == "__main__":
    main()
