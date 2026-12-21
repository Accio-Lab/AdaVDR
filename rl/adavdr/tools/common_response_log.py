from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=False)
    if hasattr(value, "dict"):
        return value.dict()
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def append_response_log(path: Path | None, label: str, payload: Any) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write(label + "\n")
        f.write(f"timestamp: {datetime.now(timezone.utc).isoformat()}\n")
        f.write("=" * 80 + "\n")
        if isinstance(payload, str):
            f.write(payload)
            if not payload.endswith("\n"):
                f.write("\n")
        else:
            f.write(json.dumps(jsonable(payload), ensure_ascii=False, indent=2))
            f.write("\n")
        f.write("\n")
