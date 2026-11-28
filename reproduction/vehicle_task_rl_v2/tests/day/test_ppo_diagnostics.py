import numpy as np
import pytest
import torch

from tests.env.test_scheduling import make_instance
from tests.graph.test_state_graph import schema
from vehicle_task_rl.algorithms.ppo import PPO, RolloutBuffer
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic


def rollout():
    torch.set_num_threads(1)
    instance = make_instance()
    env = VehicleTaskEnv(0, day_horizon_min=720)
    observation = env.reset(instance)
    graph = build_state_graph(instance, observation, schema(), action_time_features=True)
    model = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], hidden_size=16, candidate_feature_size=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    buffer = RolloutBuffer()
    while env.remaining_mask.any():
        graph = build_state_graph(instance, observation, schema(), action_time_features=True)
        with torch.no_grad():
            output = model.act(graph)
        new, reward, done, _ = env.step(output.action_index)
        buffer.add(instance, observation, output.action_pair, float(output.log_prob), float(output.value), reward, done, graph=graph)
        observation = new
    buffer.finish(1, .95)
    return model, optimizer, buffer


def test_kl_stop_reports_actual_coverage():
    model, optimizer, buffer = rollout()
    from dataclasses import replace
    buffer.entries = [replace(e, old_log_prob=e.old_log_prob + 2) for e in buffer.entries]
    before = [p.detach().clone() for p in model.parameters()]
    stats = PPO(model, optimizer, schema(), target_kl=.02, full_buffer_diagnostics=True, epochs=4, minibatch_size=2).update(buffer)
    assert stats['optimized_transitions'] == stats['unique_optimized_transitions'] == 0
    assert stats['optimization_coverage'] == 0 and stats['epochs_completed'] == 0
    assert stats['kl_trigger_batch'] == 1
    assert stats['full_buffer_diagnostics_complete'] == 1
    assert stats['full_buffer_kl_before'] > .03
    for a, b in zip(before, model.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_budget_stops_inside_optimizer_loop():
    model, optimizer, buffer = rollout()
    steps = []
    original = optimizer.step
    def step(*args, **kwargs):
        steps.append(1)
        return original(*args, **kwargs)
    optimizer.step = step
    stats = PPO(model, optimizer, schema(), epochs=4, minibatch_size=1,
                full_buffer_diagnostics=True, should_stop=lambda: len(steps) >= 1).update(buffer)
    assert len(steps) == 1
    assert stats['optimized_transitions'] == stats['unique_optimized_transitions'] == 1
    assert stats['optimization_coverage'] == 1 / len(buffer)
    assert stats['epochs_completed'] == 0
    assert stats['full_buffer_diagnostics_complete'] == 0
    assert 'full_buffer_kl_after' not in stats


def test_full_buffer_diagnostics_no_grad_and_complete_epochs():
    model, optimizer, buffer = rollout()
    stats = PPO(model, optimizer, schema(), epochs=2, minibatch_size=2,
                full_buffer_diagnostics=True).update(buffer)
    assert stats['optimized_transitions'] == 2 * len(buffer)
    assert stats['unique_optimized_transitions'] == len(buffer)
    assert stats['optimization_coverage'] == 1 and stats['epochs_completed'] == 2
    assert stats['kl_trigger_batch'] == 0
    assert stats['full_buffer_diagnostics_complete'] == 1
    assert all(np.isfinite(v) for v in stats.values())


def test_nonfinite_rollout_fails_without_step():
    model, optimizer, buffer = rollout()
    buffer.returns[0] = np.inf
    with pytest.raises(FloatingPointError):
        PPO(model, optimizer, schema(), full_buffer_diagnostics=True).update(buffer)
    assert not optimizer.state
