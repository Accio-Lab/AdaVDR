import asyncio
import json
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from adavdr.necessity.necessary import NecessaryRuntime, build_necessity_metadata, parse_timestamp
from adavdr.necessity.production import _generate_json_probe, _json_object, create_runtime, get_runtime


def _runtime(calls, *, entity="wrong", timestamp=12, frame_contains=False, search=""):
    async def answer_without_tools(question):
        calls["web"] += 1
        await asyncio.sleep(0)
        return "known answer"

    async def probe_full_video(video, description):
        calls["video"] += 1
        await asyncio.sleep(0)
        return {"entity": entity, "timestamp": timestamp}

    def answers_match(answer, expected):
        return answer == expected

    def entities_match(candidate, canonical, aliases):
        text = str(candidate).lower()
        return canonical.lower() in text or any(alias.lower() in text for alias in aliases)

    def contains(*args):
        calls["contains"] += 1
        return frame_contains

    def full_frame_search(video, seconds):
        calls["search"] += 1
        return search

    return NecessaryRuntime(
        answer_without_tools=answer_without_tools,
        probe_full_video=probe_full_video,
        answers_match=answers_match,
        entities_match=entities_match,
        timestamp_contains_entity=contains,
        full_frame_image_search=full_frame_search,
    )


def _group(runtime, iteration="step-1", group="q-1", probe="entity-1"):
    return runtime.get_group_necessity(
        iteration_key=iteration,
        group_key=group,
        probe_key=probe,
        knowledge_query="Who won?",
        expected_answer="known answer",
        video="video.mp4",
        visual_description="the athlete crossing the line",
        canonical_entity="Alice",
        aliases=("A. Example",),
    )


def test_group_probe_is_single_flight_and_iteration_scoped():
    async def run():
        calls = {"web": 0, "video": 0, "contains": 0, "search": 0}
        runtime = _runtime(calls)
        results = await asyncio.gather(*[_group(runtime) for _ in range(8)])
        assert len(results) == 8
        assert calls == {"web": 1, "video": 1, "contains": 1, "search": 0}
        assert results[0].web_search is False
        assert results[0].image_search is True
        assert results[0].temporal_grounding is True

        await _group(runtime, iteration="step-2")
        assert calls["web"] == 2
        assert calls["video"] == 2

        await runtime.clear_iteration("step-1")
        await _group(runtime)
        assert calls["web"] == 3

    asyncio.run(run())


def test_known_entity_skips_timestamp_check_and_grounding_is_unnecessary():
    async def run():
        calls = {"web": 0, "video": 0, "contains": 0, "search": 0}
        result = await _group(_runtime(calls, entity="Alice", timestamp="00:12"))
        assert result.image_search is False
        assert result.temporal_grounding is False
        assert result.timestamp_contains_entity is None
        assert calls["contains"] == 0

    asyncio.run(run())


def test_spatio_is_per_rollout_and_skips_when_not_used():
    async def run():
        calls = {"web": 0, "video": 0, "contains": 0, "search": 0}
        runtime = _runtime(calls, search="Alice biography")
        skipped = await runtime.judge_spatio(
            spatio_used=False,
            image_search_necessary=True,
            video="video.mp4",
            candidate_timestamp=5,
            canonical_entity="Alice",
        )
        assert skipped.status == "skipped"
        assert skipped.spatio_grounding is None
        assert calls["search"] == 0

        judged = await runtime.judge_spatio(
            spatio_used=True,
            image_search_necessary=True,
            video="video.mp4",
            candidate_timestamp="00:05",
            canonical_entity="Alice",
            iteration_key="step-1", sample_id="sample-1", probe_key="E1",
            normalized_bbox=(0.1, 0.1, 0.9, 0.9),
        )
        assert judged.status == "judged"
        assert judged.spatio_grounding is False
        assert calls["search"] == 1

    asyncio.run(run())


def test_parse_timestamp():
    assert parse_timestamp("01:02") == 62
    assert parse_timestamp("01:02:03") == 3723
    assert parse_timestamp(-1) is None
    assert parse_timestamp("bad") is None


def test_training_metadata_combines_group_and_rollout_levels():
    async def run():
        calls = {"web": 0, "video": 0, "contains": 0, "search": 0}
        runtime = _runtime(calls, entity="Alice")
        group = await _group(runtime)
        spatio = await runtime.judge_spatio(
            spatio_used=False,
            image_search_necessary=group.image_search,
            video="video.mp4",
            candidate_timestamp=12,
            canonical_entity="Alice",
        )
        assert build_necessity_metadata(group, spatio) == {
            "web_search": False,
            "visit_page": False,
            "image_search": False,
            "temporal_grounding": False,
            "spatio_grounding": None,
            "spatio_used": False,
            "spatio_status": "skipped",
        }

    asyncio.run(run())


def test_training_metadata_records_used_spatio_status_and_value():
    async def run():
        calls = {"web": 0, "video": 0, "contains": 0, "search": 0}
        runtime = _runtime(calls, entity="Alice")
        group = await _group(runtime)
        for expected, found_entity in ((True, False), (False, True)):
            runtime.full_frame_image_search = lambda *_: {"entity": "Alice" if found_entity else "Bob"}
            spatio = await runtime.judge_spatio(
                spatio_used=True,
                image_search_necessary=True,
                video="video.mp4",
                candidate_timestamp=12,
                canonical_entity="Alice",
                iteration_key="step-1", sample_id=f"sample-{expected}", probe_key="E1",
                normalized_bbox=(0.1, 0.1, 0.9, 0.9),
            )
            metadata = build_necessity_metadata(group, spatio)
            assert metadata["spatio_grounding"] is expected
            assert metadata["spatio_used"] is True
            assert metadata["spatio_status"] == "judged"

    asyncio.run(run())


def test_multiple_probes_in_one_group_are_cached_independently():
    async def run():
        calls = {"web": 0, "video": 0, "contains": 0, "search": 0}
        runtime = _runtime(calls)
        await asyncio.gather(
            *[_group(runtime, probe="E1:step4") for _ in range(8)],
            *[_group(runtime, probe="E2:step9") for _ in range(8)],
        )
        # The knowledge question is sample-level; visual probes are per entity.
        assert calls["web"] == 1
        assert calls["video"] == 2
        assert calls["contains"] == 2

    asyncio.run(run())


def test_metadata_can_store_multiple_segment_results():
    async def run():
        calls = {"web": 0, "video": 0, "contains": 0, "search": 0}
        runtime = _runtime(calls, entity="Alice")
        group = await _group(runtime)
        skipped = await runtime.judge_spatio(
            spatio_used=False,
            image_search_necessary=group.image_search,
            video="video.mp4",
            candidate_timestamp=12,
            canonical_entity="Alice",
        )
        metadata = build_necessity_metadata(group, skipped, probe_key="E1:step4")
        metadata = build_necessity_metadata(
            group, skipped, probe_key="E2:step9", existing=metadata
        )
        assert set(metadata["probes"]) == {"E1:step4", "E2:step9"}
        assert metadata["probes"]["E1:step4"]["image_search"] is False

    asyncio.run(run())


def test_production_factory_uses_current_policy_and_is_attached_to_args():
    async def run():
        args = SimpleNamespace(
            hf_checkpoint="checkpoint",
            sglang_router_ip="127.0.0.1",
            sglang_router_port=30000,
        )
        calls = []

        async def policy(_args, prompt, media_path=None, **_kwargs):
            calls.append((prompt, media_path))
            if media_path:
                return '{"entity": "Alice", "timestamp": "00:00:12"}'
            return "42"

        async def format_probe(prompt):
            # The production path now normalizes the policy text via a separate judge.
            assert prompt.endswith('{"entity": "Alice", "timestamp": "00:00:12"}')
            return json.loads(prompt.splitlines()[-1])

        async def match(candidate, expected, aliases, kind):
            if kind == "knowledge_answer":
                return candidate == expected
            return "alice" in str(candidate).lower()

        with patch("adavdr.necessity.production._policy_generate", policy), patch(
            "adavdr.necessity.production._judge_json", format_probe
        ), patch(
            "adavdr.necessity.production._semantic_match", match
        ):
            runtime = get_runtime(args)
            assert runtime is get_runtime(args)
            result = await runtime.get_group_necessity(
                iteration_key=1,
                group_key="q1",
                probe_key="E1:4",
                knowledge_query="What is the answer?",
                expected_answer="42",
                video="video.mp4",
                visual_description="runner",
                canonical_entity="Alice",
            )
            assert result.web_search is False
            assert result.image_search is False
            assert result.temporal_grounding is False
            assert len(calls) == 2

    asyncio.run(run())


def test_create_runtime_returns_runtime():
    args = SimpleNamespace()
    assert isinstance(create_runtime(args), NecessaryRuntime)


def test_debug_log_is_compact_and_contains_decisions():
    async def run():
        calls = {"web": 0, "video": 0, "contains": 0, "search": 0}
        runtime = _runtime(calls, entity="Alice")
        await _group(runtime)
        await _group(runtime)

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "necessary.jsonl")
        with patch.dict(os.environ, {"NECESSARY_DEBUG_LOG": path}):
            asyncio.run(run())
        with open(path, encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle]
        assert any(item["event"] == "necessary_web_result" for item in records)
        assert any(item.get("cache") == "hit" for item in records)
        assert all("answer" not in item and "prompt" not in item for item in records)


def test_json_parser_handles_think_and_trailing_json_shapes():
    expected = {"entity": "Alice", "timestamp": 12.5}
    assert _json_object('<think>reasoning</think>\n{"entity":"Alice","timestamp":12.5}') == expected
    assert _json_object('<think>unclosed reasoning\n{"entity":"Alice","timestamp":12.5}') == expected
    assert _json_object("x" * 5000 + '\n{"entity":"Alice","timestamp":12.5}\n') == expected


def test_json_probe_retries_one_non_json_response():
    async def run():
        responses = iter(["long reasoning without an object", "Alice appears at 00:00:03"])
        calls = []
        judge_responses = iter([
            {"entity": "", "timestamp": "bad"},
            {"entity": "Alice", "timestamp": "00:00:03"},
        ])

        async def policy(*args, **kwargs):
            calls.append(kwargs.get("max_new_tokens"))
            return next(responses)

        async def judge(_prompt):
            return next(judge_responses)

        with patch("adavdr.necessity.production._policy_generate", policy), patch(
            "adavdr.necessity.production._judge_json", judge
        ), patch.dict(
            os.environ,
            {"NECESSARY_POLICY_JSON_ATTEMPTS": "2", "NECESSARY_VIDEO_MAX_NEW_TOKENS": "768"},
        ):
            result = await _generate_json_probe(None, "prompt", "video.mp4", label="test")
        assert result == {"entity": "Alice", "timestamp": "00:00:03"}
        assert calls == [768, 768]

    asyncio.run(run())


def test_json_probe_retries_json_with_wrong_schema():
    async def run():
        responses = iter(["no answer", "Alice appears at 00:00:04"])
        judge_responses = iter([
            {"analysis": "not the final answer"},
            {"entity": "Alice", "timestamp": "00:00:04"},
        ])

        async def policy(*_args, **_kwargs):
            return next(responses)

        async def judge(_prompt):
            return next(judge_responses)

        with patch("adavdr.necessity.production._policy_generate", policy), patch(
            "adavdr.necessity.production._judge_json", judge
        ), patch.dict(
            os.environ, {"NECESSARY_POLICY_JSON_ATTEMPTS": "2"}
        ):
            return await _generate_json_probe(None, "prompt", "video.mp4", label="test")

    assert asyncio.run(run())["entity"] == "Alice"


def test_failed_web_probe_is_evicted_and_retried():
    async def run():
        calls = {"web": 0}

        async def flaky(_question):
            calls["web"] += 1
            if calls["web"] == 1:
                raise RuntimeError("temporary provider failure")
            return "known answer"

        runtime = NecessaryRuntime(
            answer_without_tools=flaky,
            probe_full_video=lambda *_: {"entity": "Alice", "timestamp": 1},
            answers_match=lambda answer, expected: answer == expected,
            entities_match=lambda *_: True,
            timestamp_contains_entity=lambda *_: True,
            full_frame_image_search=lambda *_: "Alice",
        )
        kwargs = dict(iteration_key="step-1", group_key="q-1",
                      knowledge_query="q", expected_answer="known answer")
        try:
            await runtime.get_web_necessity(**kwargs)
        except RuntimeError:
            pass
        else:
            raise AssertionError("probe failure must propagate")
        result = await runtime.get_web_necessity(**kwargs)
        assert result.necessary is False
        assert calls["web"] == 2

    asyncio.run(run())


def test_spatio_probe_is_single_flight_and_uses_full_cache_scope():
    async def run():
        calls = {"search": 0}

        async def search(*_args):
            calls["search"] += 1
            await asyncio.sleep(0)
            return "Alice"

        runtime = NecessaryRuntime(
            answer_without_tools=lambda *_: "",
            probe_full_video=lambda *_: {"entity": "", "timestamp": 1},
            answers_match=lambda *_: False,
            entities_match=lambda candidate, canonical, _aliases: canonical in str(candidate),
            timestamp_contains_entity=lambda *_: False,
            full_frame_image_search=search,
        )
        base = dict(
            spatio_used=True, image_search_necessary=True, video="video.mp4",
            candidate_timestamp=5, canonical_entity="Alice", iteration_key="step-1",
            sample_id="sample-1", probe_key="E1", normalized_bbox=(0.1, 0.1, 0.9, 0.9),
        )
        results = await asyncio.gather(*(runtime.judge_spatio(**base) for _ in range(8)))
        assert all(result.spatio_grounding is False for result in results)
        assert calls["search"] == 1
        await runtime.judge_spatio(**{**base, "iteration_key": "step-2"})
        await runtime.judge_spatio(**{**base, "sample_id": "sample-2"})
        await runtime.judge_spatio(**{**base, "probe_key": "E2"})
        await runtime.judge_spatio(**{**base, "candidate_timestamp": 6})
        await runtime.judge_spatio(**{**base, "normalized_bbox": (0.2, 0.2, 0.8, 0.8)})
        assert calls["search"] == 6

    asyncio.run(run())


def test_failed_spatio_probe_is_not_cached():
    async def run():
        calls = {"search": 0}

        async def flaky(*_args):
            calls["search"] += 1
            if calls["search"] == 1:
                raise RuntimeError("temporary")
            return "Alice"

        runtime = NecessaryRuntime(
            answer_without_tools=lambda *_: "",
            probe_full_video=lambda *_: {"entity": "", "timestamp": 1},
            answers_match=lambda *_: False,
            entities_match=lambda candidate, *_: "Alice" in str(candidate),
            timestamp_contains_entity=lambda *_: False,
            full_frame_image_search=flaky,
        )
        kwargs = dict(
            spatio_used=True, image_search_necessary=True, video="video.mp4",
            candidate_timestamp=5, canonical_entity="Alice", iteration_key="step-1",
            sample_id="sample-1", probe_key="E1", normalized_bbox=(0.1, 0.1, 0.9, 0.9),
        )
        try:
            await runtime.judge_spatio(**kwargs)
        except RuntimeError:
            pass
        result = await runtime.judge_spatio(**kwargs)
        assert result.spatio_grounding is False
        assert calls["search"] == 2

    asyncio.run(run())


def test_malformed_full_video_probe_fails_instead_of_defaulting():
    async def run():
        calls = {"web": 0, "video": 0, "contains": 0, "search": 0}
        runtime = _runtime(calls, timestamp="not-a-timestamp")
        try:
            await _group(runtime)
        except ValueError as exc:
            assert "invalid timestamp" in str(exc)
        else:
            raise AssertionError("malformed probe metadata must fail")

    asyncio.run(run())


def test_missing_probe_metadata_fails_instead_of_reusing_default_entity():
    async def run():
        calls = {"web": 0, "video": 0, "contains": 0, "search": 0}
        runtime = _runtime(calls)
        try:
            await runtime.get_group_necessity(
                iteration_key="step-1", group_key="q-1", probe_key=None,
                knowledge_query="Who won?", expected_answer="Alice", video="video.mp4",
                visual_description="runner", canonical_entity="Alice",
            )
        except ValueError as exc:
            assert "entity probe_key" in str(exc)
        else:
            raise AssertionError("missing entity probe key must fail")
        assert calls["web"] == calls["video"] == 0

    asyncio.run(run())


def test_json_probe_rejects_extra_fields_and_non_numeric_timestamp():
    async def run():
        responses = iter([
            '{"entity":"Alice","timestamp":3,"analysis":"x"}',
            '{"entity":"Alice","timestamp":"00:03"}',
        ])

        async def policy(*_args, **_kwargs):
            return next(responses)

        with patch("adavdr.necessity.production._policy_generate", policy), patch.dict(
            os.environ, {"NECESSARY_POLICY_JSON_ATTEMPTS": "2"}
        ):
            try:
                await _generate_json_probe(None, "prompt", "video.mp4", label="test")
            except RuntimeError as exc:
                assert "invalid JSON" in str(exc)
            else:
                raise AssertionError("strict probe schema must reject both responses")

    asyncio.run(run())
