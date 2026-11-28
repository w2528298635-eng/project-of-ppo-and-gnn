"""Behavioral guard: the breadth variable reaches every real graph consumer."""

from dataclasses import replace

import pytest
import torch

from tests.day.test_ppo_signal_kernel import day, fixture
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.models.actor_critic import HeteroActorCritic


def adapter():
    from experiments import ppo_successor_breadth_adapter_20261030 as module
    return module


@pytest.mark.parametrize("top_k,expected_edges", [(5, 90), (16, 288)])
def test_complete_collector_caches_actual_breadth_without_changing_actions(
        top_k, expected_edges):
    # A hidden K5 call in collection would leave both cached graphs at 90 edges.
    model, schema, _ = fixture(n=18)
    sample = day("train-60-000", n=18)
    buffer, rows = adapter().collect_complete(
        model, (sample,), schema, (0,), top_k=top_k,
        seed=30103001, ordinal=0, should_stop=lambda: False)
    assert len(buffer) == 18 and rows[0]["complete"] is True
    assert rows[0]["makespan"] <= 720
    assert buffer.entries[0].graph.successor_index.shape[1] == expected_edges
    assert buffer.entries[0].graph.action_pairs.shape == (36, 2)
    assert {tuple(pair) for pair in buffer.entries[0].graph.action_pairs} == {
        (vehicle, task) for vehicle in range(2) for task in range(18)}


@pytest.mark.parametrize("top_k,expected_edges", [(5, 90), (16, 288)])
def test_greedy_evaluation_uses_same_breadth_and_certifies_day(top_k, expected_edges):
    # A legacy hardcoded-K5 evaluator would report 90 edges in both arms.
    model, schema, _ = fixture(n=18)
    sample = day("train-60-000", n=18)
    result = adapter().evaluate(model, (sample,), schema, top_k=top_k,
                                should_stop=lambda: False)
    row = result["days"][0]
    assert row["initial_successor_edges"] == expected_edges
    assert row["complete"] is True and row["makespan"] <= 720
    assert row["blocked_candidate_count"] == 0
    assert sorted(pair[1] for pair in row["actions"]) == list(range(18))


def test_optimizer_binds_breadth_and_starts_from_independent_bc_weights():
    parent, schema, _ = fixture(n=18)
    k5 = adapter().make_arm(parent, schema, 5, lambda: False)
    k16 = adapter().make_arm(parent, schema, 16, lambda: False)
    assert k5["ppo"].top_k == 5 and k16["ppo"].top_k == 16
    assert k5["ppo"].entropy_coefficient == k16["ppo"].entropy_coefficient == 0
    assert k5["optimizer"].state == k16["optimizer"].state == {}
    assert all(torch.equal(a, b) for a, b in zip(parent.parameters(), k16["model"].parameters()))
    assert all(a.data_ptr() != b.data_ptr() for a, b in zip(parent.parameters(), k16["model"].parameters()))


def test_train_collector_and_evaluator_reject_test_or_invalid_breadth():
    model, schema, _ = fixture(n=18)
    sample = day("train-60-000", n=18)
    test = replace(sample, split=DatasetSplit.TEST)
    with pytest.raises(ValueError):
        adapter().collect_complete(model, (test,), schema, (0,), top_k=16,
                                   seed=30103001, ordinal=0)
    with pytest.raises(ValueError):
        adapter().evaluate(model, (test,), schema, top_k=16)
    with pytest.raises(ValueError):
        adapter().make_arm(model, schema, 6)


def test_cached_k_guard_rejects_a_k5_buffer_for_k16_optimizer():
    model, schema, _ = fixture(n=18)
    sample = day("train-60-000", n=18)
    buffer, _ = adapter().collect_complete(
        model, (sample,), schema, (0,), top_k=5, seed=30103001, ordinal=0)
    assert adapter()._cached_k_matches(buffer, schema, 5)
    with pytest.raises(ValueError, match="Cached graph successor breadth"):
        adapter()._cached_k_matches(buffer, schema, 16)


def test_real_first_optimizer_update_consumes_k16_cached_graphs():
    _, schema, graph = fixture(n=20)
    parent = HeteroActorCritic(
        graph.vehicle_x.shape[1], graph.task_x.shape[1], 8, 2, 3)
    assert len(parent.state_dict()) == 66
    samples = (day("train-60-000", n=20), day("train-60-001", n=20))
    arm = adapter().make_arm(parent, schema, 16)
    receipt = adapter().run_update(
        arm, samples, schema, (0, 1), top_k=16, seed=30103001,
        update=1, should_stop=lambda: False)
    assert receipt["top_k"] == 16
    assert receipt["complete_episodes"] == 2
    assert receipt["transitions"] == 40
    assert receipt["optimization"]["optimized_transitions"] > 0
