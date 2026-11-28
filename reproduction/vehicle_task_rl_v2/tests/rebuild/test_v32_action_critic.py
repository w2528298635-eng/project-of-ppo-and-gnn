import torch

from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import FeatureSchema
from vehicle_task_rl.rebuild.v3_graph import V3GraphSchema, build_v3_state_graph
from vehicle_task_rl.rebuild.v3_model import V3ActorCritic
from vehicle_task_rl.rebuild.v32_action_critic import V32ActionCritic


def _fixture():
    day = DailyInstance("q-fixture", DatasetSplit.TRAIN,
        (Vehicle("H", "叉车", 5.0, "A"), Vehicle("L", "叉车", 3.0, "B")),
        (Task("T", "W", "普通", "叉车", 2.0, 0, 0, 1, 1, 5, 10, 5, 30),),
        ((0.0,), (0.0,)), ((0.0,),), 720.0)
    schema = V3GraphSchema(FeatureSchema(("叉车",), ("普通",), {}, {}), (2.0,))
    graph = build_v3_state_graph(day, VehicleTaskEnv(balance_lambda=0.0).reset(day), schema)
    return graph


def test_action_q_matches_legal_action_order_and_preserves_backbone_outputs():
    torch.manual_seed(7)
    graph = _fixture()
    backbone = V3ActorCritic(graph.base.vehicle_x.shape[1],
        graph.base.task_x.shape[1], graph.context.shape[1], hidden_size=16, layers=1)
    wrapped = V32ActionCritic.from_backbone(backbone)
    expected_logits, expected_value = backbone(graph)

    logits, value, q_values = wrapped.forward_with_q(graph)

    assert logits.shape == q_values.shape == (len(graph.base.action_pairs),)
    torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)
    torch.testing.assert_close(value, expected_value, rtol=0, atol=0)
    plain_logits, plain_value = wrapped(graph)
    torch.testing.assert_close(plain_logits, expected_logits, rtol=0, atol=0)
    torch.testing.assert_close(plain_value, expected_value, rtol=0, atol=0)


def test_action_q_loss_does_not_backpropagate_into_actor_or_gnn():
    graph = _fixture()
    backbone = V3ActorCritic(graph.base.vehicle_x.shape[1],
        graph.base.task_x.shape[1], graph.context.shape[1], hidden_size=16, layers=1)
    wrapped = V32ActionCritic.from_backbone(backbone)

    _logits, _value, q_values = wrapped.forward_with_q(graph)
    q_values.square().mean().backward()

    assert all(parameter.grad is None for parameter in wrapped.backbone.parameters())
    assert any(parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0
               for parameter in wrapped.q_head.parameters())
