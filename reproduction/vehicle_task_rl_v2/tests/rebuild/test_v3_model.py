from dataclasses import replace

import numpy as np
import torch

from tests.env.test_scheduling import make_instance
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import FeatureSchema
from vehicle_task_rl.rebuild.v3_graph import V3GraphSchema, build_v3_state_graph
from vehicle_task_rl.rebuild.v3_model import V3ActorCritic


def graph_for(day):
    schema = V3GraphSchema(FeatureSchema(("叉车",), ("厂内闪送",), {}, {}),
                           (2.0, 4.0))
    return build_v3_state_graph(day, VehicleTaskEnv(balance_lambda=0).reset(day), schema)


def permuted_day(day):
    task_order = (2, 0, 1)
    vehicle_order = (1, 0)
    return replace(day,
                   vehicles=tuple(day.vehicles[i] for i in vehicle_order),
                   tasks=tuple(day.tasks[i] for i in task_order),
                   initial_empty_min=tuple(tuple(day.initial_empty_min[v][t] for t in task_order)
                                           for v in vehicle_order),
                   successor_empty_min=tuple(tuple(day.successor_empty_min[i][j]
                                                   for j in task_order) for i in task_order))


def test_v3_model_forward_and_gradient_are_finite():
    torch.manual_seed(7)
    graph = graph_for(make_instance())
    model = V3ActorCritic(graph.base.vehicle_x.shape[1], graph.base.task_x.shape[1],
                          graph.context.shape[1], hidden_size=128, layers=2)
    logits, value = model(graph)
    assert logits.shape == (len(graph.base.action_pairs),)
    assert value.ndim == 0
    assert torch.isfinite(logits).all() and torch.isfinite(value)
    (logits.square().mean() + value.square()).backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters() if parameter.requires_grad)


def test_forward_components_preserves_existing_logits_and_value():
    torch.manual_seed(29)
    graph = graph_for(make_instance())
    model = V3ActorCritic(graph.base.vehicle_x.shape[1], graph.base.task_x.shape[1],
                          graph.context.shape[1], hidden_size=32, layers=1)
    model.eval()

    with torch.no_grad():
        logits, value = model(graph)
        component_logits, component_value, action_features = model.forward_components(graph)

    torch.testing.assert_close(component_logits, logits, rtol=0, atol=0)
    torch.testing.assert_close(component_value, value, rtol=0, atol=0)
    assert action_features.shape == (len(graph.base.action_pairs),
                                     model.actor[0].in_features)


def test_v3_model_is_equivariant_to_vehicle_and_task_order():
    torch.manual_seed(11)
    day = make_instance()
    original = graph_for(day)
    permuted = graph_for(permuted_day(day))
    model = V3ActorCritic(original.base.vehicle_x.shape[1],
                          original.base.task_x.shape[1], original.context.shape[1],
                          hidden_size=32, layers=2)
    model.eval()
    with torch.no_grad():
        logits_a, value_a = model(original)
        logits_b, value_b = model(permuted)
    def keyed(graph, logits):
        return {(graph.base.vehicle_ids[v], day_id): float(score)
                for (v, t), score in zip(graph.base.action_pairs, logits)
                for day_id in (graph.base.task_ids[t],)}
    a, b = keyed(original, logits_a), keyed(permuted, logits_b)
    assert a.keys() == b.keys()
    np.testing.assert_allclose([a[key] for key in sorted(a)],
                               [b[key] for key in sorted(a)], atol=1e-4, rtol=0)
    torch.testing.assert_close(value_a, value_b, atol=1e-4, rtol=0)
