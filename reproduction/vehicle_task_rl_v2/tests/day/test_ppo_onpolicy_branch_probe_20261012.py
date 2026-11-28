"""Contract tests for the throwaway TRAIN-only branch probe."""

import pytest
import torch

from experiments.ppo_onpolicy_branch_probe_20261012 import (
    choose_non_ties,
    paired_seed,
    stochastic_branch,
    validate_pair_row,
)
from experiments.ppo_action_branch_audit_20261010 import state_signature
from experiments.tiny_overfit_probe_20261006 import new_env
from vehicle_task_rl.graph.state_graph import FeatureSchema, build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic


def _row(name, original_cost, alternative_cost):
    return {
        "instance_id": name,
        "scale": 2,
        "step": 1,
        "original_action": [0, 1],
        "alternative_action": [0, 2],
        "original": {"actions": [[0, 0], [0, 1]], "total_tardiness": original_cost},
        "alternative": {"actions": [[0, 0], [0, 2]], "total_tardiness": alternative_cost},
        "complete": True,
    }


def test_selection_is_all_and_only_deterministic_non_ties():
    rows = [
        ("pair-00.json", _row("train-60-001", 10.0, 10.0)),
        ("pair-01.json", _row("train-60-002", 10.0, 11.0)),
        ("pair-02.json", _row("train-60-003", 13.0, 11.0)),
    ]
    assert [name for name, _ in choose_non_ties(rows)] == ["pair-01.json", "pair-02.json"]


def test_invalid_split_or_prefix_is_rejected():
    row = _row("val-60-001", 10.0, 11.0)
    with pytest.raises(ValueError):
        validate_pair_row(row)
    row = _row("train-60-001", 10.0, 11.0)
    row["alternative"]["actions"][0] = [2, 0]
    with pytest.raises(ValueError):
        validate_pair_row(row)


def test_seed_is_shared_between_the_two_branches_and_unique_across_replicates():
    values = [paired_seed(3, r) for r in range(4)]
    assert len(set(values)) == 4
    assert values == [paired_seed(3, r) for r in range(4)]


def test_stochastic_suffix_is_reproducible_complete_and_read_only(day_trap_instance):
    torch.set_num_threads(1)
    schema = FeatureSchema(('叉车',), ('transport',), {}, {})
    env = new_env()
    obs = env.reset(day_trap_instance)
    graph = build_state_graph(day_trap_instance, obs, schema, 5, action_time_features=True)
    model = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1],
                              hidden_size=16, candidate_feature_size=graph.candidate_attr.shape[1])
    model.eval()
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    first = [int(x) for x in env.feasible_actions()[0]]
    with torch.no_grad():
        a = stochastic_branch(model, day_trap_instance, schema, [], first, 1234,
                              state_signature(env), lambda: False)
        b = stochastic_branch(model, day_trap_instance, schema, [], first, 1234,
                              state_signature(env), lambda: False)
    assert a == b
    assert a['complete'] and len(a['actions']) == day_trap_instance.n_tasks
    assert a['makespan'] <= 720
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
