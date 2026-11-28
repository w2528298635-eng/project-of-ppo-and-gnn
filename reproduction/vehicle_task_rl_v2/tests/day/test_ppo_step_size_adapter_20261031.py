"""The learning-rate intervention may not change K=5 sampling or evaluation."""

from dataclasses import replace
import importlib
import math

import pytest
import torch

from tests.day.test_ppo_signal_kernel import day, fixture
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.models.actor_critic import HeteroActorCritic


def adapter():
    return importlib.import_module("experiments.ppo_step_size_adapter_20261031")


def test_fresh_arms_differ_only_in_optimizer_learning_rate():
    _, schema, graph = fixture(n=20)
    parent = HeteroActorCritic(
        graph.vehicle_x.shape[1], graph.task_x.shape[1], 8, 2, 3)
    parent_before = {name: tensor.clone() for name, tensor in parent.state_dict().items()}
    control = adapter().make_arm(parent, schema, 3e-5, lambda: False)
    treatment = adapter().make_arm(parent, schema, 1e-5, lambda: False)
    assert len(parent_before) == 66
    assert control["optimizer"].state == treatment["optimizer"].state == {}
    assert control["optimizer"].param_groups[0]["lr"] == 3e-5
    assert treatment["optimizer"].param_groups[0]["lr"] == 1e-5
    assert control["ppo"].top_k == treatment["ppo"].top_k == 5
    assert control["ppo"].entropy_coefficient == treatment["ppo"].entropy_coefficient == 0
    for name, tensor in parent.state_dict().items():
        assert torch.equal(tensor, parent_before[name])
        assert torch.equal(control["model"].state_dict()[name], tensor)
        assert torch.equal(treatment["model"].state_dict()[name], tensor)
        assert control["model"].state_dict()[name].data_ptr() != tensor.data_ptr()
        assert treatment["model"].state_dict()[name].data_ptr() != tensor.data_ptr()


@pytest.mark.parametrize("lr", [0., 1e-4, float("nan"), True, "1e-5"])
def test_unfrozen_learning_rate_is_rejected(lr):
    parent, schema, _ = fixture(n=18)
    with pytest.raises(ValueError, match="learning rate"):
        adapter().make_arm(parent, schema, lr, lambda: False)


def test_real_k5_update_consumes_complete_train_day_and_keeps_finite_parameters():
    _, schema, graph = fixture(n=20)
    parent = HeteroActorCritic(
        graph.vehicle_x.shape[1], graph.task_x.shape[1], 8, 2, 3)
    samples = (day("train-60-000", n=20), day("train-60-001", n=20))
    arm = adapter().make_arm(parent, schema, 1e-5, lambda: False)
    receipt = adapter().run_update(
        arm, samples, schema, (0, 1), update=1, seed=30103001,
        should_stop=lambda: False)
    assert receipt["top_k"] == 5
    assert receipt["complete_episodes"] == 2
    assert receipt["transitions"] == 40
    assert receipt["optimization"]["optimized_transitions"] > 0
    assert all(bool(torch.isfinite(tensor).all()) for tensor in arm["model"].state_dict().values())
    assert all(math.isfinite(row["total_tardiness"]) and row["makespan"] <= 720
               for row in receipt["rows"])


def test_wrong_graph_breadth_and_malformed_seed_fail_closed():
    parent, schema, _ = fixture(n=18)
    sample = day("train-60-000", n=18)
    arm = adapter().make_arm(parent, schema, 1e-5, lambda: False)
    arm["top_k"] = 16
    with pytest.raises(ValueError, match="breadth"):
        adapter().run_update(arm, (sample,), schema, (0,), update=1,
                             seed=30103001, should_stop=lambda: False)
    arm["top_k"] = 5
    with pytest.raises(ValueError, match="TRAIN-only"):
        adapter().run_update(arm, (sample,), schema, (0,), update=1,
                             seed=-1, should_stop=lambda: False)


def test_test_split_never_enters_collector_or_greedy_evaluation():
    parent, schema, _ = fixture(n=18)
    test_day = replace(day("train-60-000", n=18), split=DatasetSplit.TEST)
    arm = adapter().make_arm(parent, schema, 1e-5, lambda: False)
    with pytest.raises(ValueError):
        adapter().run_update(arm, (test_day,), schema, (0,), update=1,
                             seed=30103001, should_stop=lambda: False)
    with pytest.raises(ValueError):
        adapter().evaluate(parent, (test_day,), schema, lambda: False)

