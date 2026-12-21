"""Strict, auditable per-turn anchor-clue judge used by AdaVDR."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import aiohttp


def enabled() -> bool:
    return os.environ.get("TRAIN_METHOD", "grpo").strip().lower() == "nasa_grpo"


def core_clues(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    clues = metadata.get("core_clues") or metadata.get("evidence_entities") or metadata.get("expected_entities") or []
    result = []
    for index, clue in enumerate(clues):
        if not isinstance(clue, dict) or clue.get("given_in_question"):
            continue
        canonical = clue.get("canonical") or clue.get("name")
        if not canonical:
            continue
        result.append({
            "id": clue.get("id", f"E{index + 1}"),
            "name": canonical,
            "type": clue.get("type") or clue.get("source_tool") or "entity",
            "description": clue.get("description") or f"Identify, verify, or use {canonical}",
            "aliases": clue.get("aliases") or [],
        })
    if not result:
        raise ValueError("NASA-GRPO rollout has no usable core_clues/expected_entities")
    return result


SUPPORTED_PROCESS_TOOLS = {"image_search", "web_search", "visit_page"}


def merge_turn_credit(existing: dict[str, Any], judgement: dict[str, Any], *, score: float,
                      source_tool: str, credited_tool: str, multiplier: float,
                      new_clue_ids: list[str]) -> dict[str, Any]:
    """Accumulate independent evidence credits that land on the same turn."""
    previous_score = float(existing.get("score", 0.0))
    previous_events = list(existing.get("credit_events", []))
    if previous_score > 0.0 and not previous_events:
        previous_events.append({
            "source": existing.get("credit_source"),
            "credited_tool": existing.get("credited_tool"),
            "multiplier": existing.get("credit_multiplier"),
            "score": previous_score,
            "newly_rewarded_clue_ids": list(existing.get("newly_rewarded_clue_ids", [])),
        })
    event = {
        "source": f"{source_tool}_result",
        "credited_tool": credited_tool,
        "multiplier": multiplier,
        "score": float(score),
        "newly_rewarded_clue_ids": list(new_clue_ids),
    }
    credited = dict(judgement)
    credited["score"] = previous_score + float(score)
    for field in ("criteria", "matched_entities", "new_entities"):
        credited[field] = list(dict.fromkeys(
            list(existing.get(field, [])) + list(judgement.get(field, []))
        ))
    credited["credit_source"] = event["source"]
    credited["credited_tool"] = credited_tool
    credited["credit_multiplier"] = multiplier
    credited["newly_rewarded_clue_ids"] = list(dict.fromkeys(
        list(existing.get("newly_rewarded_clue_ids", [])) + list(new_clue_ids)
    ))
    credited["credit_events"] = previous_events + [event]
    return credited


def create_scoring_messages(*, question: str, answer: str, clues: list[dict], turn: int,
                            context: Any, assistant: str, observation: Any,
                            tool_name: str = "image_search") -> list[dict[str, str]]:
    if tool_name not in SUPPORTED_PROCESS_TOOLS:
        raise ValueError(f"unsupported NASA-GRPO process-reward tool: {tool_name}")
    rubric = {
        "directly_discovers_clue": 1.0,
        "directly_verifies_clue": 0.8,
        "relevant_but_not_evidence": 0.0,
        "no_relevant_returned_evidence": 0.0,
    }
    max_chars = int(os.environ.get("NASA_GRPO_CONTEXT_MAX_CHARS", "12000"))
    def compact(value):
        if isinstance(value, dict):
            value = {key: value.get(key) for key in ("role", "content", "tool_call_id") if key in value}
        text = json.dumps(value, ensure_ascii=False, default=str)
        return text if len(text) <= max_chars else text[:max_chars] + "...[truncated]"

    evidence_kind = "page content" if tool_name == "visit_page" else "returned titles/snippets"
    entity_scope = (
        "For image_search, the listed clues are visual entity-identification targets. "
        "Score whether the CURRENT RESULT identifies a listed entity, not whether it also "
        "answers the question's later attribute, material, number, date, or external fact. "
        "For example, if the clue is 'FIFA Women's World Cup Trophy' and the result reliably "
        "names that trophy, it can receive entity-discovery credit even when it does not state "
        "what the trophy base is made from. The question is context only. "
        if tool_name == "image_search" else ""
    )
    payload = {
        "background_question_do_not_score": question,
        "evaluation_scope": (
            "Identify a listed visual entity from the current result; downstream question attributes are not required."
            if tool_name == "image_search" else
            "Discover or verify a listed clue from the current result."
        ),
        "core_clues": clues,
        "turn": turn,
        "current_tool": tool_name,
        "current_tool_call": assistant,
        "current_tool_result": compact(observation),
        "rubric": rubric,
    }
    return [
        {"role": "system", "content": (
            f"You score the RESULT of one {tool_name} call in a video deep-research trajectory. "
            "Judge whether the returned search evidence discovers or verifies a listed entity/event clue. "
            + entity_scope +
            "Use only current_tool_call and current_tool_result as evidence. "
            "Do not infer from search intent, prior or later web research, reasoning, or the final answer. "
            f"A well-phrased query is not evidence. If the {evidence_kind} does not directly discover "
            "or verify a listed clue, score 0. Positive scores require at least one matching clue id in "
            "matched_entities. Return JSON only."
        )},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, default=str) + (
            '\nReturn exactly: {"score": number, "criteria": [integers], '
            '"matched_entities": [ids], "new_entities": [strings], '
            '"error_type": null|string, "explanation": string}. Score must be in [0, 2].'
        )},
    ]


def parse_result(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"anchor judge returned invalid JSON: {raw[:200]!r}") from exc
    if (
        not isinstance(value, dict)
        or "score" not in value
        or isinstance(value.get("score"), bool)
        or not isinstance(value.get("score"), (int, float))
    ):
        raise ValueError(f"anchor judge result lacks numeric score: {raw[:200]!r}")
    score = float(value["score"])
    if not 0.0 <= score <= 2.0:
        raise ValueError(f"anchor judge score outside [0,2]: {score}")
    return {
        "score": score,
        "criteria": [int(x) for x in value.get("criteria", [])],
        "matched_entities": list(value.get("matched_entities", [])),
        "new_entities": list(value.get("new_entities", [])),
        "error_type": value.get("error_type"),
        "explanation": str(value.get("explanation", "")),
    }


async def score_turn(*, question: str, answer: str, clues: list[dict], turn: int,
                     context: Any, assistant: str, observation: Any,
                     tool_name: str = "image_search") -> tuple[dict[str, Any], int]:
    url = os.environ.get("NASA_GRPO_ANCHOR_API_BASE", "").rstrip("/")
    model = os.environ.get("NASA_GRPO_ANCHOR_MODEL_NAME", "")
    if not url or not model:
        raise RuntimeError("NASA_GRPO_ANCHOR_API_BASE and NASA_GRPO_ANCHOR_MODEL_NAME are required")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("NASA_GRPO_ANCHOR_API_KEY", "")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    messages = create_scoring_messages(
        question=question, answer=answer, clues=clues, turn=turn,
        context=context, assistant=assistant, observation=observation, tool_name=tool_name,
    )
    payload = {"model": model, "messages": messages, "temperature": 0.0, "top_p": 0.95, "n": 1}
    timeout = float(os.environ.get("NASA_GRPO_ANCHOR_TIMEOUT", "120"))
    attempts = int(os.environ.get("NASA_GRPO_ANCHOR_MAX_ATTEMPTS", "3"))
    retry_wait = float(os.environ.get("NASA_GRPO_ANCHOR_RETRY_WAIT_SECONDS", "5"))
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            client_timeout = aiohttp.ClientTimeout(total=timeout)
            async with aiohttp.ClientSession(timeout=client_timeout) as session:
                async with session.post(url, json=payload, headers=headers) as response:
                    body = await response.text()
                    response.raise_for_status()
                    content = json.loads(body)["choices"][0]["message"]["content"]
                    return parse_result(content or ""), attempt - 1
        except Exception as exc:
            last_error = exc
            if attempt < attempts:
                await asyncio.sleep(retry_wait)
    raise RuntimeError(f"anchor judge failed after {attempts} attempts") from last_error


def append_audit(record: dict[str, Any]) -> None:
    path = os.environ.get("NASA_GRPO_AUDIT_LOG", "")
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    clean = dict(record)
    clean["logged_at"] = time.time()
    # One append/write call keeps individual JSONL records intact across rollout workers.
    fd = os.open(target, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o640)
    try:
        os.write(fd, (json.dumps(clean, ensure_ascii=False, default=str) + "\n").encode())
    finally:
        os.close(fd)
