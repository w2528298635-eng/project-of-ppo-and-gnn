"""Matched first4/spread4 PPO training must change only selected actor credit."""

import importlib

import numpy as np
import pytest
import torch

from tests.day.test_ppo_signal_kernel import day, fixture
from vehicle_task_rl.algorithms.ppo import compute_gae


def core():
    return importlib.import_module("experiments.ppo_multistate_credit_core_20261023")


def test_plan_has_six_matched_blocks_and_eight_exposures_per_day():
    bank = [day(f"train-{scale}-{index:03d}", n=scale)
            for scale in (60, 80, 100) for index in range(4)]
    plan = core().episode_plan(bank, 23102301)
    assert len(plan) == 96
    assert [plan.count(index) for index in range(12)] == [8] * 12
    assert all(len({plan[start + offset] for offset in (0, 4, 8, 12)}) == 4
               for start in range(0, 96, 16))
    with pytest.raises(ValueError):
        core().episode_plan(bank, 17101701)


def test_arms_start_identical_with_fresh_independent_optimizers():
    parent, schema, _ = fixture(n=4)
    arms = core().make_arms(parent, schema)
    assert set(arms) == {"first4", "spread4"}
    assert arms["first4"]["model"] is not arms["spread4"]["model"]
    for arm in arms.values():
        assert arm["optimizer"].state == {}
        assert arm["optimizer"].param_groups[0]["lr"] == 3e-5
        assert arm["ppo"].target_kl == .02
        assert all(torch.equal(value, parent.state_dict()[key])
                   for key, value in arm["model"].state_dict().items())


@pytest.mark.parametrize("mode,positions", [("first4", (0,)),
                                               ("spread4", (0, 1, 2, 3))])
def test_collector_keeps_original_mc_critic_targets_and_untouched_actor(mode, positions):
    model, schema, _ = fixture(n=4)
    bank = [day("train-60-000", n=4)]
    buffer, rows = core().collect_days(model, bank, schema, (0,),
                                       seed=23102301, ordinal=0, arm=mode)
    reference, returns = compute_gae(
        np.asarray([entry.reward for entry in buffer.entries]),
        np.asarray([entry.old_value for entry in buffer.entries]),
        np.asarray([entry.done for entry in buffer.entries]), 1., 1.)
    assert len(rows) == 1 and len(rows[0]["branches"]) == 4
    assert buffer.first_indices == positions
    np.testing.assert_array_equal(buffer.returns, returns)
    np.testing.assert_array_equal(buffer.mc_advantages, reference)
    for index in range(4):
        expected = rows[0]["raw_credits"][index] if index in positions else reference[index]
        assert buffer.advantages[index] == pytest.approx(expected)
    normalized = core().normalize_first_credit(
        buffer.advantages, buffer.mc_advantages,
        first_indices=buffer.first_indices, device=torch.device("cpu"))
    baseline = torch.as_tensor(reference, dtype=torch.float32)
    baseline = (baseline - baseline.mean()) / baseline.std(unbiased=False).clamp_min(1e-8)
    assert torch.equal(normalized[[i for i in range(4) if i not in positions]],
                       baseline[[i for i in range(4) if i not in positions]])
