from __future__ import annotations

import pytest

from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from tests.env.test_scheduling import action_index, make_instance


def test_reward_telescopes_to_normalized_tardiness_and_final_imbalance() -> None:
    env = VehicleTaskEnv(balance_lambda=0.05)
    env.reset(make_instance())
    rewards = []
    for vehicle, task in ((0, 0), (1, 2), (0, 1)):
        _, reward, _, _ = env.step(action_index(env, vehicle, task))
        rewards.append(reward)
    metrics = compute_metrics(env)

    assert sum(rewards) == pytest.approx(
        -metrics.total_tardiness / (env.instance.n_tasks * env.instance.h_ref)
        - 0.05 * metrics.final_imbalance
    )


def test_fixed_global_scale_preserves_raw_tardiness_weight_across_days() -> None:
    from dataclasses import replace
    returns = []
    for h_ref in (60.0, 600.0):
        env = VehicleTaskEnv(balance_lambda=0.0, reward_scale_min=1000.0)
        env.reset(replace(make_instance(), h_ref=h_ref))
        total = 0.0
        for vehicle, task in ((0, 0), (1, 2), (0, 1)):
            _, reward, _, _ = env.step(action_index(env, vehicle, task))
            total += reward
        assert total == pytest.approx(-compute_metrics(env).total_tardiness / 1000.0)
        returns.append(total)
    assert returns[0] == returns[1]


def test_fixed_reward_scale_rejects_zero_and_nonfinite_values() -> None:
    for value in (0, -1, float('inf'), float('nan')):
        with pytest.raises(ValueError, match="scale"):
            VehicleTaskEnv(reward_scale_min=value)
