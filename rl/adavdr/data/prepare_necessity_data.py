#!/usr/bin/env python3
"""Select/enrich AdaVDR rows from the canonical necessity corpus.

This utility only copies an existing schema-version-2 ``necessary_probe`` by
sample_id. It deliberately refuses missing/duplicate IDs and never synthesizes
probe content.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sample_id(row: dict) -> str:
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else row
    value = meta.get("sample_id")
    if not isinstance(value, str) or not value:
        raise RuntimeError("row lacks sample_id")
    return value


def attach(selection: list[dict], canonical: list[dict]) -> list[dict]:
    probes: dict[str, dict] = {}
    for row in canonical:
        sid = sample_id(row)
        if sid in probes:
            raise RuntimeError(f"duplicate canonical sample_id: {sid}")
        probe = row.get("necessary_probe")
        if not isinstance(probe, dict) or probe.get("schema_version") != 2:
            raise RuntimeError(f"canonical row lacks necessary_probe v2: {sid}")
        probes[sid] = probe
    output = []
    seen: set[str] = set()
    for row in selection:
        sid = sample_id(row)
        if sid in seen:
            raise RuntimeError(f"duplicate selection sample_id: {sid}")
        seen.add(sid)
        if sid not in probes:
            raise RuntimeError(f"no canonical necessary_probe for: {sid}")
        copied = dict(row)
        if isinstance(copied.get("metadata"), dict):
            copied["metadata"] = dict(copied["metadata"])
            copied["metadata"]["necessary_probe"] = probes[sid]
        else:
            copied["necessary_probe"] = probes[sid]
        output.append(copied)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = attach(read_rows(args.selection), read_rows(args.canonical))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[necessity-data] wrote={len(rows)} path={args.output}")


if __name__ == "__main__":
    main()
