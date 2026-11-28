"""Tiny exact labels must agree with the environment, without a rule guard."""

from dataclasses import replace

import pytest

from experiments.tiny_overfit_probe_20261006 import build_bank, exact_reference
from tests.day.test_tiny_overfit_probe import fleet
from vehicle_task_rl.env.scheduling import VehicleTaskEnv


def test_oracle_matches_old_complete_day_exact_value_and_action_set():
    from vehicle_task_rl.rebuild.v3_oracle import TinyExactOracle

    day = build_bank(fleet())[0]
    reference = exact_reference(day, lambda: False)
    observation = VehicleTaskEnv(balance_lambda=0, reward_scale_min=720).reset(day)
    oracle = TinyExactOracle(day)
    value, actions = oracle.optimal_actions(observation)
    assert value == pytest.approx(reference["total_tardiness"])
    assert tuple(reference["action_pairs"][0]) in actions
    assert actions
    assert oracle.visited_states > 0


def test_oracle_includes_both_equal_vehicle_actions_and_excludes_rule_guard():
    from vehicle_task_rl.rebuild.v3_oracle import TinyExactOracle

    original = build_bank(fleet())[0]
    vehicles = (original.vehicles[0],
                replace(original.vehicles[0], vehicle_id="same_other"))
    day = replace(original, vehicles=vehicles, tasks=original.tasks[:1],
                  initial_empty_min=((1.0,), (1.0,)),
                  successor_empty_min=((0.0,),))
    env = VehicleTaskEnv(balance_lambda=0, reward_scale_min=720)
    obs = env.reset(day)
    value, actions = TinyExactOracle(day).optimal_actions(obs)
    assert value >= 0
    assert set(actions) == {(0, 0), (1, 0)}


def test_oracle_rejects_large_or_uncertified_micro_day():
    from vehicle_task_rl.rebuild.v3_oracle import TinyExactOracle

    day = build_bank(fleet())[0]
    with pytest.raises(ValueError, match="tiny|bound"):
        TinyExactOracle(replace(day, tasks=day.tasks * 3))
