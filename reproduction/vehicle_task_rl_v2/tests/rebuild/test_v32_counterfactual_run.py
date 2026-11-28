import torch

from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import FeatureSchema
from vehicle_task_rl.rebuild.v3_graph import V3GraphSchema, build_v3_state_graph
from vehicle_task_rl.rebuild.v32_counterfactual_run import (
    build_arm_models, evaluate_actor_only, screen_gate,
)
from vehicle_task_rl.rebuild.v32_counterfactual_ppo import (
    PPOEntry, vcritic_ppo_update,
)


def _fixture():
    day = DailyInstance("run-fixture", DatasetSplit.TRAIN,
        (Vehicle("H", "叉车", 5.0, "A"), Vehicle("L", "叉车", 3.0, "B")),
        (Task("T", "W", "普通", "叉车", 2.0, 0, 0, 1, 1, 5, 10, 5, 30),),
        ((0.0,), (0.0,)), ((0.0,),), 720.0)
    schema = V3GraphSchema(FeatureSchema(("叉车",), ("普通",), {}, {}), (2.0,))
    graph = build_v3_state_graph(day, VehicleTaskEnv(balance_lambda=0).reset(day), schema)
    return day, schema, graph


def test_all_arms_start_with_matching_actor_and_q_initialization():
    day, schema, graph = _fixture()

    models = build_arm_models(graph, seed=72, device="cpu")
    logits = {arm: model(graph)[0].detach() for arm, model in models.items()}

    for arm in ("B", "C", "D"):
        torch.testing.assert_close(logits["A"], logits[arm], rtol=0, atol=0)
    for name, value in models["B"].q_head.state_dict().items():
        torch.testing.assert_close(value, models["C"].q_head.state_dict()[name],
                                   rtol=0, atol=0)
        torch.testing.assert_close(value, models["D"].q_head.state_dict()[name],
                                   rtol=0, atol=0)


def test_actor_only_evaluation_never_queries_q_or_branches():
    day, schema, graph = _fixture()
    models = build_arm_models(graph, seed=73, device="cpu")
    model = models["C"]
    model.forward_with_q = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("Q head used in inference"))

    rows = evaluate_actor_only(model, (day,), schema, device="cpu")

    assert len(rows) == 1
    assert rows[0]["completed"] is True
    assert rows[0]["instance_id"] == day.instance_id


def test_screen_gate_stops_on_low_coverage_weak_or_insufficient_diagnostic_signal():
    passed = screen_gate(
        sampled_days=100, gate_days=8, diagnostic_pairs=40,
        pairwise_accuracy=0.60, complete_paths=True, finite=True)
    low_coverage = screen_gate(
        sampled_days=100, gate_days=4, diagnostic_pairs=40,
        pairwise_accuracy=0.60, complete_paths=True, finite=True)
    weak_order = screen_gate(
        sampled_days=100, gate_days=8, diagnostic_pairs=40,
        pairwise_accuracy=0.50, complete_paths=True, finite=True)
    insufficient = screen_gate(
        sampled_days=100, gate_days=8, diagnostic_pairs=12,
        pairwise_accuracy=0.80, complete_paths=True, finite=True)

    assert passed["status"] == "pass"
    assert low_coverage["status"] == "stop_low_gate_coverage"
    assert weak_order["status"] == "stop_no_q_order_signal"
    assert insufficient["status"] == "stop_insufficient_diagnostic_pairs"


def test_screen_gate_stops_on_incomplete_or_nonfinite_paths():
    result = screen_gate(sampled_days=100, gate_days=50,
                         diagnostic_pairs=50, pairwise_accuracy=0.8,
                         complete_paths=False, finite=True)
    assert result["status"] == "stop_invalid_rollout"


def test_vcritic_arm_reuses_original_micro_ppo_update():
    day, schema, graph = _fixture()
    model = build_arm_models(graph, seed=74, device="cpu")["A"]
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
    logits, value = model(graph)
    entries = [PPOEntry(graph, tuple(map(tuple, graph.base.action_pairs.tolist())),
                        0, logits.detach().cpu(), float(value.detach()),
                        mc_return=-0.01, reward=-0.01, done=True)]
    before = {key: tensor.detach().clone()
              for key, tensor in model.state_dict().items()}

    stats = vcritic_ppo_update(
        model, optimizer, entries, epochs=1, effective_batch=1, microbatch=1,
        target_kl=0.02, rng=__import__("numpy").random.default_rng(4))

    assert stats["transitions"] == 1
    assert any(not torch.equal(before[key], value)
               for key, value in model.state_dict().items())
