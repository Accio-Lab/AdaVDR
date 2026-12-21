"""Atomic characterization tests for the model/tool wire protocol.

Some tests intentionally document permissive legacy behavior.  They make the
remaining protocol gaps visible without inventing validation not implemented
by the production environment.
"""

import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from adavdr.rollout import env


class ExtractionContractTests(unittest.TestCase):
    def test_missing_answer_is_not_extracted(self):
        self.assertIsNone(env._extract_answer("plain final text"))

    def test_duplicate_answers_currently_select_first(self):
        self.assertEqual(env._extract_answer("<answer>first</answer><answer>second</answer>"), "first")

    def test_answer_and_tool_conflict_answer_currently_wins(self):
        text = '<answer>done</answer><tool_call>{"name":"search","arguments":{"query":["x"]}}</tool_call>'
        self.assertEqual(env._extract_answer(text), "done")
        self.assertEqual(env._extract_tool_call(text)["name"], "search")

    def test_invalid_tool_json_is_rejected(self):
        self.assertIsNone(env._extract_tool_call('<tool_call>{"name":</tool_call>'))

    def test_stringified_arguments_are_parsed(self):
        call = env._extract_tool_call(
            '<tool_call>{"name":"search","arguments":"{query: [\\"x\\"]}"}</tool_call>'
        )
        self.assertEqual(call, {"name": "search", "arguments": {"query": ["x"]}})


class ArgumentContractTests(unittest.TestCase):
    def test_required_parameter_is_enforced(self):
        schema = {
            "image_search": {
                "type": "object",
                "required": ["timestamp", "query"],
                "properties": {"timestamp": {"type": "string"}, "query": {"type": "string"}},
            }
        }
        error = env._tool_argument_format_error(
            {"name": "image_search", "arguments": {"timestamp": "00:00:01"}}, schema
        )
        self.assertIn("arguments.query is required", error)

    def test_timestamp_format_and_range(self):
        for value in ("0:00:01", "00:60:00", "00:00:60", 1, None):
            with self.subTest(value=value):
                self.assertFalse(env._valid_timestamp(value))
        self.assertTrue(env._valid_timestamp("12:59:59"))

    def test_temporal_span_order_is_enforced(self):
        error = env._tool_argument_format_error({
            "name": "temporal_grounding",
            "arguments": {"temporal_target": "person", "temporal_span": ["00:00:09", "00:00:01"]},
        })
        self.assertIn("start must not be after end", error)

    def test_bbox_schema_rejects_wrong_shape(self):
        schema = {"crop": {"type": "object", "required": ["bbox"], "properties": {
            "bbox": {"type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "number"}}
        }}}
        error = env._tool_argument_format_error({"name": "crop", "arguments": {"bbox": [1, 2, 3]}}, schema)
        self.assertIn("at least 4", error)

    def test_bbox_coordinate_order_is_currently_not_validated(self):
        schema = {"crop": {"type": "object", "required": ["bbox"], "properties": {
            "bbox": {"type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "number"}}
        }}}
        self.assertIsNone(env._tool_argument_format_error(
            {"name": "crop", "arguments": {"bbox": [10, 10, 1, 1]}}, schema
        ))

    def test_image_search_grounding_precondition_is_currently_not_validated(self):
        self.assertIsNone(env._tool_argument_format_error(
            {"name": "image_search", "arguments": {"timestamp": "00:00:01"}}
        ))


class TurnResultContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_result_is_returned_on_same_turn(self):
        interaction = env.DeepResearchEnv(
            args=SimpleNamespace(), max_turns=2, supported_tool_names=["search"]
        )
        interaction._tool_parameter_schemas = {
            "search": {"type": "object", "required": ["query"], "properties": {"query": {"type": "array"}}}
        }
        interaction._execute_tool_async = AsyncMock(return_value={"result": "OBS"})
        obs, reward, done, info = await interaction.step_async(
            '<tool_call>{"name":"search","arguments":{"query":["x"]}}</tool_call>'
        )
        self.assertEqual(obs["role"], "tool")
        self.assertIn("OBS", obs["obs_str"])
        self.assertEqual(info["tool_call"]["name"], "search")
        self.assertEqual(info["tool_result"], {"result": "OBS"})
        self.assertEqual(interaction._tool_call_log[-1]["turn"], 1)
        self.assertEqual(reward, 0.0)
        self.assertFalse(done)


class BadPatternMaskTests(unittest.IsolatedAsyncioTestCase):
    async def test_exhausted_bad_pattern_retries_zero_training_masks(self):
        from adavdr.rollout import generate as rollout
        from slime.utils.types import Sample

        sample = Sample(index=1, prompt="x", label="y", metadata={})

        async def bad_once(*args, **kwargs):
            result = Sample(index=1, prompt="x", label="y", metadata={"bad_pattern": True})
            result.loss_mask = [1, 1, 1]
            result.train_metadata = {
                "turn_reward_mask": [True], "turn_tool_types": ["web_search"]
            }
            return result

        with patch.object(rollout, "_generate_once", side_effect=bad_once), patch.dict(
            os.environ, {"BAD_PATTERN_MAX_ATTEMPTS": "2"}
        ):
            result = await rollout.generate(SimpleNamespace(), sample, None, evaluation=False)

        self.assertEqual(result.loss_mask, [0, 0, 0])
        self.assertEqual(result.train_metadata["turn_reward_mask"], [False])
        self.assertEqual(result.train_metadata["turn_tool_types"], ["unscored"])
        self.assertTrue(result.metadata["bad_pattern_training_masked"])
        self.assertEqual(result.metadata["bad_pattern_retry_count"], 1)


if __name__ == "__main__":
    unittest.main()
