"""Behavior checks for the isolated tiny-day diagnostic, not formal training."""
from dataclasses import replace
import itertools

import pytest

from vehicle_task_rl.domain import Vehicle
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from experiments.tiny_overfit_probe_20261006 import build_bank, exact_reference


def fleet():
    return (Vehicle('a', '货车', 8, 'a'), Vehicle('b', '货车', 8, 'b'),
            Vehicle('other', '叉车', 10, 'c'))


def test_bank_is_fixed_nontrivial_and_separate():
    bank = build_bank(fleet())
    assert bank == build_bank(fleet())
    assert [d.n_tasks for d in bank] == [4, 4, 6, 6, 8, 8]
    assert len({d.instance_id for d in bank}) == 6
    for day in bank:
        assert day.instance_id.startswith('diagnostic_tiny_')
        assert day.vehicles == fleet()
        assert day.n_tasks * (max(t.processing_min for t in day.tasks) + 8) < 720
        assert all(t.minimum_tonnage == 8 and t.required_category == '货车' for t in day.tasks)
        assert any(t.due_min < t.processing_min for t in day.tasks)


def test_exact_reference_matches_independent_environment_enumeration():
    day = build_bank(fleet())[0]
    reference = exact_reference(day, lambda: False)
    best = float('inf')
    # Independent enumeration of every assignment and order, using actual env rewards.
    for order in itertools.permutations(range(day.n_tasks)):
        for vehicles in itertools.product((0, 1), repeat=day.n_tasks):
            env = VehicleTaskEnv(balance_lambda=0, reward_scale_min=1, day_horizon_min=720)
            env.reset(day)
            tardiness = 0
            for vehicle, task in zip(vehicles, order):
                pairs = env.feasible_actions()
                index = next(i for i, p in enumerate(pairs) if tuple(p) == (vehicle, task))
                _, reward, _, _ = env.step(index)
                tardiness -= reward
            best = min(best, tardiness)
    assert reference['exact'] is True
    assert reference['total_tardiness'] == pytest.approx(best)
    assert best > 0
    assert len(reference['action_pairs']) == day.n_tasks


def test_reference_deadline_does_not_claim_exact():
    with pytest.raises(TimeoutError):
        exact_reference(build_bank(fleet())[0], lambda: True)


def test_reference_rejects_wrong_fleet():
    with pytest.raises(ValueError):
        build_bank((Vehicle('a', '货车', 8, 'a'),))


def test_reference_rejects_unproven_horizon_bound():
    day = build_bank(fleet())[0]
    tasks = tuple(replace(t, load_min=800) for t in day.tasks)
    with pytest.raises(ValueError):
        exact_reference(replace(day, tasks=tasks), lambda: False)


def test_real_ppo_updates_weights_and_eval_preserves_rng():
    import copy
    import torch
    from vehicle_task_rl.algorithms.ppo import RolloutBuffer
    from vehicle_task_rl.graph.state_graph import FeatureSchema, build_state_graph
    from vehicle_task_rl.models.actor_critic import HeteroActorCritic
    from experiments.tiny_overfit_probe_20261006 import new_env, rollout, make_ppo, evaluate
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(99)
        schema = FeatureSchema(('叉车', '货车'), ('卡车运输',),
            {'origin_lon': 121.6, 'origin_lat': 31.3, 'destination_lon': 121.6, 'destination_lat': 31.3}, {})
        bank = build_bank(fleet())
        graph = build_state_graph(bank[0], new_env().reset(bank[0]), schema, 5, action_time_features=True)
        model = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], 128, 2, 3)
        before = copy.deepcopy(model.state_dict())
        buffer = RolloutBuffer()
        for day in bank:
            result = rollout(model, day, schema, deterministic=False, buffer=buffer)
            assert result['complete'] and result['makespan'] < 720
        assert len(buffer) == 36
        buffer.finish(1., .95)
        _, ppo = make_ppo(model, schema)
        stats = ppo.update(buffer)
        assert stats['optimized_transitions'] > 0
        assert stats['ppo_minibatches'] > 0
        assert stats['optimization_coverage'] == 1
        assert all(torch.isfinite(t).all() for t in model.state_dict().values())
        assert any(not torch.equal(t, before[k]) for k, t in model.state_dict().items() if k.startswith('actor.'))
        rng = torch.get_rng_state().clone()
        evaluation = evaluate(model, bank, schema, samples=2)
        assert torch.equal(torch.get_rng_state(), rng)
        assert len(evaluation['days']) == 6
        assert evaluation['stochastic_total_mean'] > 0
    finally:
        torch.set_num_threads(old_threads)
