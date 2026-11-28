from __future__ import annotations

import torch
import pytest

from tests.env.test_scheduling import make_instance
from tests.graph.test_state_graph import schema
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import batch_state_graphs, build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic


def make_graph():
    env = VehicleTaskEnv()
    observation = env.reset(make_instance())
    return build_state_graph(env.instance, observation, schema(), top_k=2)


def test_forward_shapes_probabilities_and_deterministic_action() -> None:
    graph = make_graph()
    model = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], hidden_size=32)
    logits, value = model(graph)
    output = model.act(graph, deterministic=True)

    assert logits.shape == (len(graph.action_pairs),)
    assert value.shape == ()
    assert torch.isfinite(logits).all() and torch.isfinite(value)
    assert torch.softmax(logits, dim=0).sum().item() == pytest.approx(1.0)
    assert output.action_index == int(torch.argmax(logits).item())
    assert tuple(graph.action_pairs[output.action_index]) == output.action_pair


def test_gradients_reach_all_major_components() -> None:
    graph = make_graph()
    model = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], hidden_size=32)
    logits, value = model(graph)
    loss = -torch.log_softmax(logits, dim=0)[0] + value.square()
    loss.backward()

    groups = (model.vehicle_encoder, model.task_encoder, model.layers, model.actor, model.critic)
    for group in groups:
        gradients = [parameter.grad for parameter in group.parameters() if parameter.requires_grad]
        assert gradients and any(
            gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
            for gradient in gradients
        )


def test_cpu_forward_is_repeatable_after_reseeding() -> None:
    graph = make_graph()
    torch.manual_seed(123)
    first = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], hidden_size=32)
    result1 = first(graph)
    torch.manual_seed(123)
    second = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], hidden_size=32)
    result2 = second(graph)
    torch.testing.assert_close(result1[0], result2[0], rtol=0, atol=0)
    torch.testing.assert_close(result1[1], result2[1], rtol=0, atol=0)


def test_disconnected_graph_batch_matches_individual_forwards() -> None:
    graph = make_graph()
    model = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], hidden_size=32)
    model.eval()
    individual_logits, individual_value = model(graph)
    batched = batch_state_graphs([graph, graph])
    batch_logits, batch_values = model(batched)
    action_count = len(graph.action_pairs)
    torch.testing.assert_close(batch_logits[:action_count], individual_logits)
    torch.testing.assert_close(batch_logits[action_count:], individual_logits)
    torch.testing.assert_close(batch_values, individual_value.repeat(2))


def test_three_dimensional_candidate_edges_keep_one_dimensional_successors() -> None:
    env = VehicleTaskEnv()
    instance = make_instance()
    observation = env.reset(instance)
    graph = build_state_graph(instance, observation, schema(), action_time_features=True)
    model = HeteroActorCritic(
        graph.vehicle_x.shape[1], graph.task_x.shape[1], hidden_size=16,
        candidate_feature_size=3,
    )
    logits, value = model(batch_state_graphs([graph, graph]))
    assert logits.shape == (2 * len(graph.action_pairs),)
    assert value.shape == (2,)
    (logits.square().mean() + value.square().mean()).backward()
    assert torch.isfinite(logits).all()
