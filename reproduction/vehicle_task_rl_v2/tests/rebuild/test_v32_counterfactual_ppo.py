import numpy as np
import torch

from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import FeatureSchema
from vehicle_task_rl.rebuild.v3_graph import V3GraphSchema, build_v3_state_graph
from vehicle_task_rl.rebuild.v3_model import V3ActorCritic
from vehicle_task_rl.rebuild.v32_action_critic import V32ActionCritic
from vehicle_task_rl.rebuild.v32_counterfactual_ppo import (
    PPOEntry, collect_counterfactual_rollout, compute_counterfactual_advantages,
    counterfactual_ppo_update,
)


def _fixture():
    day = DailyInstance("ppo-fixture", DatasetSplit.TRAIN,
        (Vehicle("H", "叉车", 5.0, "A"), Vehicle("L", "叉车", 3.0, "B")),
        (Task("T-flex", "W1", "普通", "叉车", 2.0, 0, 0, 1, 1, 10, 10, 5, 100),
         Task("U-restricted", "W2", "普通", "叉车", 4.0, 0, 0, 2, 2,
              10, 20, 5, 160)),
        ((0.0, 2.0), (3.0, 0.0)),
        ((0.0, 1.0), (2.0, 0.0)), 300.0)
    schema = V3GraphSchema(FeatureSchema(("叉车",), ("普通",), {}, {}), (2.0, 4.0))
    graph = build_v3_state_graph(day, VehicleTaskEnv(balance_lambda=0.0).reset(day), schema)
    return day, schema, graph


def test_q_advantage_is_delayed_and_uses_old_policy_expectation():
    returns = torch.tensor([1.0])
    values = torch.tensor([0.0])
    old_logits = (torch.tensor([0.0, 0.0]),)
    old_q = (torch.tensor([0.0, 2.0]),)
    actions = torch.tensor([0])
    selected = torch.tensor([True])

    early = compute_counterfactual_advantages(returns, values, old_logits, old_q,
                                               actions, selected, update_index=10)
    active = compute_counterfactual_advantages(returns, values, old_logits, old_q,
                                                actions, selected, update_index=11)

    torch.testing.assert_close(early, torch.tensor([1.0]))
    torch.testing.assert_close(active, torch.tensor([-1.0]))


def test_counterfactual_update_trains_q_and_actor_and_reports_coverage():
    torch.manual_seed(5)
    _day, _schema, graph = _fixture()
    backbone = V3ActorCritic(graph.base.vehicle_x.shape[1], graph.base.task_x.shape[1],
                             graph.context.shape[1], hidden_size=16, layers=1)
    model = V32ActionCritic.from_backbone(backbone)
    logits, value, _q = model.forward_with_q(graph)
    pairs = tuple(tuple(map(int, pair)) for pair in graph.base.action_pairs.tolist())
    entries = [
        PPOEntry(graph, pairs, 0, logits.detach().cpu(), float(value.detach()),
                 0.1, True, ((pairs[0], -0.2), (pairs[1], -0.3))),
        PPOEntry(graph, pairs, 1, logits.detach().cpu(), float(value.detach()),
                 0.3, True, ((pairs[0], -0.2), (pairs[1], -0.3))),
    ]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}

    result = counterfactual_ppo_update(model, optimizer, entries, arm="C",
        update_index=11, epochs=1, effective_batch=2, microbatch=2,
        target_kl=1.0, rng=np.random.default_rng(7))

    assert result["optimized_transitions"] == 2
    assert result["q_target_count"] >= 4
    assert np.isfinite(result["q_loss_mean"])
    assert any(not torch.equal(before[name], value)
               for name, value in model.state_dict().items())


def test_collector_keeps_complete_path_and_matches_branch_counts_for_c_and_d():
    day, schema, graph = _fixture()
    backbone = V3ActorCritic(graph.base.vehicle_x.shape[1], graph.base.task_x.shape[1],
                             graph.context.shape[1], hidden_size=16, layers=1)
    model = V32ActionCritic.from_backbone(backbone)

    def collect(arm, matched_gate_ids=None):
        actor_rng = torch.Generator(device="cpu").manual_seed(91)
        return collect_counterfactual_rollout(
            model, (day,), schema, arm=arm, day_rng=np.random.default_rng(17),
            actor_rng=actor_rng, branch_seed=230, branch_repeats=2,
            matched_gate_ids=matched_gate_ids,
            device="cpu", should_stop=lambda: False)

    c_entries, c_days = collect("C")
    d_entries, d_days = collect("D", {day.instance_id})
    unmatched_d_entries, unmatched_d_days = collect("D", set())
    b_entries, b_days = collect("B")

    assert len(c_entries) == len(d_entries) == len(b_entries) == day.n_tasks
    assert c_days[0]["gate_found"] is True
    assert len(c_days[0]["branch_receipt"].high_continuations) == 2
    assert len(d_days[0]["branch_receipt"].high_continuations) == 2
    assert unmatched_d_days[0]["branch_receipt"] is None
    assert not unmatched_d_entries[0].q_advantage_selected
    assert b_days[0]["branch_receipt"] is None
    assert c_entries[0].branch_targets
    assert b_entries[0].q_advantage_selected
    assert len(c_entries[0].action_pairs) == len(c_entries[0].old_logits)
