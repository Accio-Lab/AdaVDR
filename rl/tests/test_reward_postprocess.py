import math
import unittest
from types import SimpleNamespace

from adavdr.rewards.normalize import _tool_type_rms_normalize, post_process


def _sample(group, outcome, scores, mask, tools):
    return SimpleNamespace(
        group_index=group,
        train_metadata={
            "outcome_reward": outcome,
            "turn_scores": scores,
            "turn_reward_mask": mask,
            "turn_tool_types": tools,
            "turn_necessity": ["necessary"] * len(scores),
            "turn_necessity_weight": [1.0] * len(scores),
            "turn_clue_ids": [[f"clue-{index}"] for index in range(len(scores))],
        },
    )


class ToolTypeRmsTest(unittest.TestCase):
    def test_normalizes_across_groups_but_separates_tools(self):
        values = [1.0, 2.0, 3.0, 4.0, 10.0, 10.0, 10.0, 10.0]
        tools = ["image_search"] * 4 + ["web_search"] * 4
        result, diagnostics = _tool_type_rms_normalize(values, tools)

        image_rms = math.sqrt(7.5)
        self.assertAlmostEqual(result[0], 1.0 / image_rms, places=5)
        self.assertAlmostEqual(result[4], 1.0, places=5)
        self.assertEqual(diagnostics["image_search"]["event_count"], 4)
        self.assertTrue(diagnostics["web_search"]["rms_applied"])

    def test_sparse_tool_keeps_raw_scores(self):
        result, diagnostics = _tool_type_rms_normalize(
            [0.25, 0.5, 1.0], ["temporal_grounding"] * 3
        )
        self.assertEqual(result, [0.25, 0.5, 1.0])
        self.assertFalse(diagnostics["temporal_grounding"]["rms_applied"])

    def test_empty_and_zero_events_are_finite(self):
        self.assertEqual(_tool_type_rms_normalize([], []), ([], {}))
        result, diagnostics = _tool_type_rms_normalize([0.0] * 4, ["web_search"] * 4)
        self.assertEqual(result, [0.0] * 4)
        self.assertTrue(all(math.isfinite(value) for value in result))
        self.assertFalse(diagnostics["web_search"]["rms_applied"])

    def test_post_process_keeps_outcome_group_zscore_and_audit_metadata(self):
        samples = [
            _sample(0, 0.0, [1.0], [True], ["image_search"]),
            _sample(0, 1.0, [2.0], [True], ["image_search"]),
            _sample(1, 0.0, [3.0], [True], ["image_search"]),
            _sample(1, 1.0, [4.0], [True], ["image_search"]),
        ]
        post_process(None, samples)

        self.assertAlmostEqual(samples[0].train_metadata["normalized_outcome_reward"], -1.0, places=5)
        self.assertAlmostEqual(samples[1].train_metadata["normalized_outcome_reward"], 1.0, places=5)
        diagnostics = samples[0].train_metadata["process_normalization"]
        self.assertEqual(diagnostics["method"], "batch_tool_type_rms")
        self.assertEqual(diagnostics["tools"]["image_search"]["event_count"], 4)
        self.assertGreater(samples[0].train_metadata["normalized_turn_scores"][0], 0.0)

    def test_no_enabled_events_is_finite(self):
        samples = [_sample(0, 1.0, [0.0], [False], ["unscored"])]
        post_process(None, samples)
        metadata = samples[0].train_metadata
        self.assertEqual(metadata["normalized_turn_scores"], [0.0])
        self.assertEqual(metadata["turn_scale"], 1.0)
        self.assertEqual(metadata["process_normalization"]["tools"], {})

    def test_rejects_metadata_misalignment(self):
        samples = [_sample(0, 1.0, [1.0], [True], [])]
        with self.assertRaisesRegex(RuntimeError, "misaligned"):
            post_process(None, samples)

    def test_rejects_non_finite_process_scores(self):
        with self.assertRaisesRegex(RuntimeError, "NaN or infinity"):
            _tool_type_rms_normalize([float("nan")], ["web_search"])


if __name__ == "__main__":
    unittest.main()
