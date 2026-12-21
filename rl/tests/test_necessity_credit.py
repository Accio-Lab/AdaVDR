"""Focused unit tests for AdaVDR rollout necessity weighting."""

import unittest
from types import SimpleNamespace

from adavdr.rollout.generate import (
    _credited_turns_for_event,
    _bbox_from_tool_call,
    _necessity_probe_map,
    _necessity_weight,
    _probe_for_clue_id,
    _resolve_necessity_iteration_key,
    _necessity_sample_id,
    _timestamp_from_tool_call,
)


def _metadata(probe_count=2):
    return {
        "necessary_probe": {
            "schema_version": 2,
            "knowledge_query": "Which fact?",
            "expected_answer": "answer",
            "visual_probes": [
                {
                    "entity_index": index,
                    "canonical": f"entity-{index}",
                    "aliases": [],
                    "visual_description": f"visual-{index}",
                    "reference_segment": {"source_step": index + 3},
                }
                for index in range(probe_count)
            ],
        }
    }


class NecessityWeightTests(unittest.TestCase):
    def test_necessary_is_one(self):
        self.assertEqual(_necessity_weight([True]), ("necessary", 1.0))

    def test_unnecessary_is_half(self):
        self.assertEqual(_necessity_weight([False]), ("unnecessary", 0.5))

    def test_multi_entity_uses_any_necessary(self):
        self.assertEqual(_necessity_weight([False, True]), ("necessary", 1.0))

    def test_missing_decision_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            _necessity_weight([])


class ProbeMappingTests(unittest.TestCase):
    def test_fresh_sample_uses_current_rollout_context_first(self):
        from slime.rollout import sample_hooks
        from slime.utils.types import Sample

        sample = Sample(index=9, rollout_id=None, metadata={})
        sample_hooks.set_current_rollout_id(42)
        try:
            self.assertEqual(
                _resolve_necessity_iteration_key(sample, evaluation=False), 42
            )
        finally:
            sample_hooks.set_current_rollout_id(None)

    def test_evaluation_has_safe_iteration_fallback(self):
        from slime.rollout import sample_hooks
        from slime.utils.types import Sample

        sample_hooks.set_current_rollout_id(None)
        sample = Sample(index=9, rollout_id=None, metadata={})
        self.assertEqual(
            _resolve_necessity_iteration_key(sample, evaluation=True), "evaluation"
        )

    def test_sample_id_falls_back_to_index_but_never_none(self):
        from slime.utils.types import Sample

        self.assertEqual(_necessity_sample_id(Sample(index=7, metadata={})), 7)
        with self.assertRaisesRegex(ValueError, "sample_id"):
            _necessity_sample_id(Sample(index=None, metadata={}))

    def test_v2_clue_ids_map_to_distinct_zero_based_entities(self):
        probes, contract = _necessity_probe_map(_metadata())
        self.assertEqual(_probe_for_clue_id("E1", probes)["canonical"], "entity-0")
        self.assertEqual(_probe_for_clue_id("E2", probes)["canonical"], "entity-1")
        self.assertNotEqual(
            _probe_for_clue_id("E1", probes)["entity_index"],
            _probe_for_clue_id("E2", probes)["entity_index"],
        )
        self.assertEqual(contract["knowledge_query"], "Which fact?")

    def test_missing_probe_does_not_silently_discount(self):
        probes, _ = _necessity_probe_map(_metadata(1))
        with self.assertRaisesRegex(ValueError, "no necessity visual probe"):
            _probe_for_clue_id("E2", probes)

    def test_duplicate_entity_index_fails_fast(self):
        metadata = _metadata(2)
        metadata["necessary_probe"]["visual_probes"][1]["entity_index"] = 0
        with self.assertRaisesRegex(ValueError, "duplicate"):
            _necessity_probe_map(metadata)

    def test_wrong_schema_fails_fast(self):
        with self.assertRaisesRegex(ValueError, "schema_version=2"):
            _necessity_probe_map({"necessary_probe": {"schema_version": 1}})


class CausalCreditTests(unittest.TestCase):
    def test_visual_chain_retains_unit_base_multipliers(self):
        turns = _credited_turns_for_event(
            effective_score=1.0,
            turn_index=2,
            tool="image_search",
            pending_grounding_turns=[(0, "temporal_grounding"), (1, "timestamp_grounding")],
            pending_web_search_turns=[],
        )
        self.assertEqual(turns, [
            (2, "image_search", 1.0),
            (1, "timestamp_grounding", 1.0),
            (0, "temporal_grounding", 1.0),
        ])

    def test_web_visit_chain_retains_unit_base_multipliers(self):
        turns = _credited_turns_for_event(
            effective_score=1.0,
            turn_index=1,
            tool="visit_page",
            pending_grounding_turns=[],
            pending_web_search_turns=[(0, "web_search")],
        )
        self.assertEqual(turns, [(1, "visit_page", 1.0), (0, "web_search", 1.0)])

    def test_wrong_failed_or_repeated_event_has_no_credit(self):
        self.assertEqual(_credited_turns_for_event(
            effective_score=0.0, turn_index=2, tool="image_search",
            pending_grounding_turns=[(0, "temporal_grounding")],
            pending_web_search_turns=[],
        ), [])

    def test_timestamp_parser_supports_both_wire_formats(self):
        native = '<tool_call><function=image_search><parameter=timestamp>"00:00:04"</parameter></function></tool_call>'
        legacy = '<tool_call>{"name":"image_search","arguments":{"timestamp":"00:00:05"}}</tool_call>'
        self.assertEqual(_timestamp_from_tool_call(native), "00:00:04")
        self.assertEqual(_timestamp_from_tool_call(legacy), "00:00:05")

    def test_bbox_parser_supports_both_wire_formats(self):
        native = '<tool_call><function=spatio_grounding><parameter=bbox>[1,2,3,4]</parameter></function></tool_call>'
        legacy = '<tool_call>{"name":"spatio_grounding","arguments":{"bbox":[[1,2,3,4]]}}</tool_call>'
        self.assertEqual(_bbox_from_tool_call(native), [1, 2, 3, 4])
        self.assertEqual(_bbox_from_tool_call(legacy), [[1, 2, 3, 4]])


if __name__ == "__main__":
    unittest.main()
