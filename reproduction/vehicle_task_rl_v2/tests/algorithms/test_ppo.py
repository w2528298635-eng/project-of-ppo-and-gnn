from __future__ import annotations

import numpy as np
import torch

from tests.env.test_scheduling import make_instance
from tests.graph.test_state_graph import schema
from vehicle_task_rl.algorithms.ppo import (
    PPO,
    RolloutBuffer,
    clipped_policy_objective,
    compute_gae,
)
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic


def test_gae_handles_multiple_episode_lengths_and_done_boundaries() -> None:
    advantages, returns = compute_gae(
        rewards=np.array([1.0, 2.0, 10.0]),
        values=np.array([0.5, 0.5, 1.0]),
        dones=np.array([False, True, True]),
        gamma=1.0,
        gae_lambda=1.0,
    )
    np.testing.assert_allclose(advantages, [2.5, 1.5, 9.0])
    np.testing.assert_allclose(returns, [3.0, 2.0, 10.0])


def test_clipped_surrogate_matches_hand_calculation() -> None:
    old = torch.zeros(3)
    ratios = torch.tensor([0.7, 1.0, 1.3])
    new = ratios.log()
    advantages = torch.ones(3)
    objective = clipped_policy_objective(new, old, advantages, clip_ratio=0.2)
    torch.testing.assert_close(objective, torch.tensor([0.7, 1.0, 1.2]))


def test_clipped_surrogate_handles_negative_advantage() -> None:
    old = torch.zeros(2)
    new = torch.tensor([0.7, 1.3]).log()
    advantages = -torch.ones(2)
    objective = clipped_policy_objective(new, old, advantages, clip_ratio=0.2)
    torch.testing.assert_close(objective, torch.tensor([-0.8, -1.3]))


def test_one_episode_ppo_update_is_finite() -> None:
    instance = make_instance()
    feature_schema = schema()
    env = VehicleTaskEnv()
    observation = env.reset(instance)
    first_graph = build_state_graph(instance, observation, feature_schema, top_k=2)
    model = HeteroActorCritic(first_graph.vehicle_x.shape[1], first_graph.task_x.shape[1], hidden_size=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    buffer = RolloutBuffer()
    done = False
    while not done:
        graph = build_state_graph(instance, observation, feature_schema, top_k=2)
        output = model.act(graph)
        next_observation, reward, done, _ = env.step(output.action_index)
        buffer.add(
            instance,
            observation,
            output.action_pair,
            float(output.log_prob.detach()),
            float(output.value.detach()),
            reward,
            done,
            graph=graph,
        )
        observation = next_observation
    buffer.finish(gamma=1.0, gae_lambda=0.95)
    stats = PPO(model, optimizer, feature_schema, top_k=2, epochs=2, minibatch_size=2).update(buffer)
    assert all(np.isfinite(value) for value in stats.values())


def test_ppo_rebuilds_time_edges_and_reports_diagnostics() -> None:
    torch.set_num_threads(1)
    instance = make_instance()
    env = VehicleTaskEnv()
    observation = env.reset(instance)
    graph = build_state_graph(instance, observation, schema(), action_time_features=True)
    model = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1],
                             hidden_size=16, candidate_feature_size=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    buffer = RolloutBuffer()
    done = False
    while not done:
        graph = build_state_graph(instance, observation, schema(), action_time_features=True)
        with torch.no_grad():
            output = model.act(graph)
        next_observation, reward, done, _ = env.step(output.action_index)
        buffer.add(instance, observation, output.action_pair, float(output.log_prob),
                   float(output.value), reward, done)  # explicitly exercise graph rebuild
        observation = next_observation
    buffer.finish(1.0, 0.99)
    stats = PPO(model, optimizer, schema(), epochs=1, minibatch_size=2, target_kl=0.02).update(buffer)
    assert stats['ppo_minibatches'] > 0
    assert stats['approx_kl'] >= 0
    assert 0 <= stats['clip_fraction'] <= 1
    assert all(np.isfinite(value) for value in stats.values())


def test_kl_guard_does_not_apply_far_off_policy_gradient():
    torch.set_num_threads(1)
    instance = make_instance()
    env = VehicleTaskEnv()
    observation = env.reset(instance)
    graph = build_state_graph(instance, observation, schema())
    model = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], hidden_size=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    with torch.no_grad():
        output = model.act(graph)
    buffer = RolloutBuffer()
    buffer.add(instance, observation, output.action_pair, float(output.log_prob) + 2.0,
               float(output.value), -1.0, True, graph=graph)
    buffer.finish(1.0, 0.99)
    before = [value.detach().clone() for value in model.parameters()]
    stats = PPO(model, optimizer, schema(), epochs=2, target_kl=0.02).update(buffer)
    assert stats['kl_early_stop'] == 1
    assert stats['ppo_minibatches'] == 0
    assert stats['approx_kl'] > 0.02
    for old, new in zip(before, model.parameters()):
        torch.testing.assert_close(old, new, rtol=0, atol=0)
