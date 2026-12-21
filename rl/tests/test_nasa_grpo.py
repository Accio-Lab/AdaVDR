"""Check the credit assigned to assistant and tool tokens without a GPU group."""

import sys
from types import SimpleNamespace

import torch

from adavdr.advantage.nasa_grpo import compute_nasa_grpo_advantages


def test_process_credit_stays_on_credited_turn(monkeypatch):
    mpu = SimpleNamespace(get_context_parallel_world_size=lambda: 1)
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
    monkeypatch.setenv("NASA_GRPO_PROCESS_GAMMA", "0")
    monkeypatch.setenv("NASA_GRPO_TURN_WEIGHT", "0.3")
    monkeypatch.setenv("NASA_GRPO_OUTCOME_WEIGHT", "1")
    metadata = {
        "turn_scores": [1, 0],
        "turn_reward_mask": [True, False],
        "turn_boundaries": [1, 4],
        "turn_tool_types": ["web_search", "unscored"],
        "turn_necessity": ["necessary", "unscored"],
        "turn_necessity_weight": [1, 0],
        "turn_clue_ids": [["E1"], []],
        "normalized_outcome_reward": 1.0,
        "normalized_turn_scores": [2.0, 0.0],
    }
    batch = {
        "metadata": [metadata, metadata],
        "response_lengths": [5, 5],
        "loss_masks": [torch.tensor([1, 1, 0, 1, 1]), torch.zeros(5)],
        "kl": [torch.zeros(5), torch.zeros(5)],
    }
    compute_nasa_grpo_advantages(SimpleNamespace(kl_coef=0.0), batch)
    torch.testing.assert_close(batch["nasa_grpo_process_advantages"][0], torch.tensor([0.6, 0.6, 0, 0, 0]))
    torch.testing.assert_close(batch["advantages"][0], torch.tensor([1.6, 1.6, 0, 1, 1]))
    torch.testing.assert_close(batch["advantages"][1], torch.zeros(5))
