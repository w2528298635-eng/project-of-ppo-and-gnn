import numpy as np

from dataclasses import replace

from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.rebuild.v3_graph import V3GraphSchema
from vehicle_task_rl.rebuild.v3_model import V3ActorCritic
from vehicle_task_rl.graph.state_graph import FeatureSchema
from vehicle_task_rl.rebuild.v32_counterfactual_branch import (
    BranchSpec, rollout_pair, select_branch_spec, select_random_flexible_spec,
)


def _schema():
    return V3GraphSchema(FeatureSchema(("叉车",), ("普通",), {}, {}), (2.0, 4.0))


def _scarcity_day(*, restricted_due=160.0):
    vehicles = (Vehicle("H", "叉车", 5.0, "A"),
                Vehicle("L", "叉车", 3.0, "B"))
    tasks = (
        Task("T-flex", "W1", "普通", "叉车", 2.0, 0, 0, 1, 1,
             10.0, 10.0, 5.0, 100.0),
        Task("U-restricted", "W2", "普通", "叉车", 4.0, 0, 0, 2, 2,
             10.0, 20.0, 5.0, restricted_due),
    )
    day = DailyInstance("scarcity-fixture", DatasetSplit.TRAIN, vehicles, tasks,
        ((0.0, 2.0), (3.0, 0.0)),
        ((0.0, 1.0), (2.0, 0.0)), 300.0)
    env = VehicleTaskEnv(balance_lambda=0.0, reward_scale_min=720.0,
                         day_horizon_min=None)
    observation = env.reset(day)
    return day, env, observation


def test_selects_flexible_task_high_vehicle_pair_from_live_legal_actions():
    day, env, observation = _scarcity_day()

    spec = select_branch_spec(day, observation, env.feasible_actions(), step_index=0)

    assert spec is not None
    assert (spec.task_index, spec.high_vehicle_index, spec.low_vehicle_index) == (0, 0, 1)
    assert spec.flexible_task_id == "T-flex"
    assert spec.restricted_task_id == "U-restricted"
    assert spec.action_pairs == ((0, 0), (1, 0))


def test_rejects_pair_outside_frozen_due_window():
    day, env, observation = _scarcity_day(restricted_due=191.0)

    spec = select_branch_spec(day, observation, env.feasible_actions(), step_index=0)

    assert spec is None


def test_rejects_state_when_restricted_task_has_more_than_two_live_vehicles():
    day, env, observation = _scarcity_day()
    expanded = DailyInstance(day.instance_id, day.split,
        day.vehicles + (Vehicle("H2", "叉车", 6.0, "C"),
                        Vehicle("H3", "叉车", 7.0, "D")), day.tasks,
        day.initial_empty_min + ((0.0, 1.0), (0.0, 1.5)),
        day.successor_empty_min, day.h_ref)
    env = VehicleTaskEnv(balance_lambda=0.0, reward_scale_min=720.0,
                         day_horizon_min=None)
    observation = env.reset(expanded)

    spec = select_branch_spec(expanded, observation, env.feasible_actions(), step_index=0)

    assert spec is None


def _model_for(day):
    import torch
    from vehicle_task_rl.rebuild.v3_graph import build_v3_state_graph

    schema = _schema()
    observation = VehicleTaskEnv(balance_lambda=0.0).reset(day)
    graph = build_v3_state_graph(day, observation, schema)
    return V3ActorCritic(graph.base.vehicle_x.shape[1],
                         graph.base.task_x.shape[1],
                         graph.context.shape[1], hidden_size=16, layers=1)


def test_pair_replays_both_forced_actions_as_complete_deterministic_paths():
    day, env, observation = _scarcity_day()
    spec = select_branch_spec(day, observation, env.feasible_actions(), step_index=0)
    model = _model_for(day)

    receipt = rollout_pair(model, day, (), spec, rng_state=41, repeats=2,
                           schema=_schema(), device="cpu")
    again = rollout_pair(model, day, (), spec, rng_state=41, repeats=2,
                         schema=_schema(), device="cpu")

    assert receipt.instance_id == day.instance_id
    assert len(receipt.high_continuations) == len(receipt.low_continuations) == 2
    for branch, forced_pair in ((receipt.high_continuations, spec.action_pairs[0]),
                                (receipt.low_continuations, spec.action_pairs[1])):
        for trajectory in branch:
            assert trajectory.action_pairs[0] == forced_pair
            assert trajectory.completed
            assert len(trajectory.action_pairs) == day.n_tasks
            assert abs(trajectory.reward_sum * -720.0
                       - trajectory.total_tardiness_min) < 1e-6
    assert [x.action_pairs for x in receipt.high_continuations] == [
        x.action_pairs for x in again.high_continuations]
    assert [x.action_pairs for x in receipt.low_continuations] == [
        x.action_pairs for x in again.low_continuations]


def test_pair_keeps_full_paths_that_exceed_720_minutes():
    day, env, observation = _scarcity_day()
    tasks = (replace(day.tasks[0], load_min=500.0, loaded_travel_min=250.0,
                     unload_min=30.0), day.tasks[1])
    long_day = replace(day, tasks=tasks)
    env = VehicleTaskEnv(balance_lambda=0.0, reward_scale_min=720.0,
                         day_horizon_min=None)
    observation = env.reset(long_day)
    spec = select_branch_spec(long_day, observation, env.feasible_actions(),
                              step_index=0)
    model = _model_for(long_day)

    receipt = rollout_pair(model, long_day, (), spec, rng_state=41, repeats=1,
                           schema=_schema(), device="cpu")

    trajectories = receipt.high_continuations + receipt.low_continuations
    assert all(item.completed and len(item.action_pairs) == long_day.n_tasks
               for item in trajectories)
    assert all(item.within_720 is False and item.max_completion_min > 720.0
               for item in trajectories)


def test_random_flexible_control_is_reproducible_and_path_bounded():
    day, env, observation = _scarcity_day()
    path_states = ((0, observation, env.feasible_actions()),)

    first = select_random_flexible_spec(day, path_states, rng=np.random.default_rng(19))
    second = select_random_flexible_spec(day, path_states, rng=np.random.default_rng(19))
    none = select_random_flexible_spec(day, (), rng=np.random.default_rng(19))

    assert first == second
    assert first is not None and first.step_index == 0
    assert first.restricted_task_id is None
    assert first.action_pairs[0][1] == first.action_pairs[1][1]
    assert none is None


def test_pair_target_is_suffix_return_not_prefix_return():
    day, _env, _observation = _scarcity_day()
    prefix_task = Task("P", "WP", "普通", "叉车", 2.0, 0, 0, 1, 1,
                       10.0, 20.0, 5.0, 5.0)
    day = DailyInstance(day.instance_id, day.split, day.vehicles,
        day.tasks + (prefix_task,),
        ((0.0, 2.0, 0.0), (3.0, 0.0, 0.0)),
        ((0.0, 1.0, 2.0), (2.0, 0.0, 1.0), (1.0, 2.0, 0.0)), day.h_ref)
    spec = BranchSpec(1, 0, 0, 1, "T-flex", "U-restricted", ((0, 0), (1, 0)))
    model = _model_for(day)

    receipt = rollout_pair(model, day, ((0, 2),), spec, rng_state=9, repeats=1,
                           schema=_schema(), device="cpu")
    trajectory = receipt.high_continuations[0]

    assert trajectory.action_pairs[0] == (0, 2)
    assert trajectory.suffix_tardiness_min == trajectory.total_tardiness_min - 30.0
    assert abs(trajectory.suffix_reward_sum * -720.0
               - trajectory.suffix_tardiness_min) < 1e-6
