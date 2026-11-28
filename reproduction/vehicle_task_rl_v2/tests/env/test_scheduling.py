from __future__ import annotations

import numpy as np
import pytest

from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.env.scheduling import VehicleTaskEnv


def make_instance() -> DailyInstance:
    vehicles = (
        Vehicle("V1", "叉车", 5.0, "A"),
        Vehicle("V2", "叉车", 3.0, "B"),
    )
    tasks = (
        Task("T1", "W1", "厂内闪送", "叉车", 2.0, 0, 0, 1, 1, 5, 10, 5, 25),
        Task("T2", "W2", "厂内闪送", "叉车", 4.0, 0, 0, 2, 2, 5, 20, 5, 40),
        Task("T3", "W3", "厂内闪送", "叉车", 2.0, 0, 0, 3, 3, 5, 5, 5, 20),
    )
    return DailyInstance(
        "tiny",
        DatasetSplit.TRAIN,
        vehicles,
        tasks,
        ((1.0, 10.0, 2.0), (4.0, 1.0, 4.0)),
        ((0.0, 3.0, 7.0), (6.0, 0.0, 2.0), (4.0, 5.0, 0.0)),
        60.0,
    )


def action_index(env: VehicleTaskEnv, vehicle: int, task: int) -> int:
    actions = env.feasible_actions()
    return next(i for i, pair in enumerate(actions.tolist()) if pair == [vehicle, task])


def test_exact_append_only_timeline_and_task_removal() -> None:
    env = VehicleTaskEnv(balance_lambda=0.05)
    observation = env.reset(make_instance())
    assert observation.remaining_mask.tolist() == [True, True, True]

    observation, _, done, info = env.step(action_index(env, 0, 0))
    assert not done
    assert info["completion_min"] == pytest.approx(21.0)
    assert observation.vehicle_available.tolist() == pytest.approx([21.0, 0.0])
    assert observation.vehicle_workload.tolist() == pytest.approx([21.0, 0.0])
    assert observation.vehicle_last_task.tolist() == [0, -1]
    assert observation.remaining_mask.tolist() == [False, True, True]

    observation, _, _, info = env.step(action_index(env, 0, 2))
    assert info["completion_min"] == pytest.approx(43.0)
    assert observation.vehicle_workload[0] == pytest.approx(43.0)


def test_masks_category_and_tonnage_but_not_future_busy_vehicle() -> None:
    env = VehicleTaskEnv()
    env.reset(make_instance())
    pairs = set(map(tuple, env.feasible_actions().tolist()))
    assert (1, 1) not in pairs  # V2 is only 3T, T2 requires 4T.
    assert (0, 1) in pairs
    env.step(action_index(env, 0, 0))
    assert (0, 1) in set(map(tuple, env.feasible_actions().tolist()))


def test_observation_snapshot_cannot_be_mutated_or_changed_by_later_step() -> None:
    env = VehicleTaskEnv()
    before = env.reset(make_instance())
    original = before.vehicle_available.copy()
    with pytest.raises(ValueError):
        before.vehicle_available[0] = 99
    env.step(action_index(env, 0, 0))
    np.testing.assert_array_equal(before.vehicle_available, original)


def test_action_pairs_are_sorted_by_vehicle_id_then_task_id() -> None:
    env = VehicleTaskEnv()
    env.reset(make_instance())
    pairs = env.feasible_actions().tolist()
    labels = [(env.instance.vehicles[v].vehicle_id, env.instance.tasks[t].task_id) for v, t in pairs]
    assert labels == sorted(labels)
