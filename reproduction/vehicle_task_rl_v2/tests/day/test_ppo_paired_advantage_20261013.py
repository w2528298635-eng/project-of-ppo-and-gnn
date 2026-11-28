"""New-stage behavioral tests: paired TRAIN signal, unguarded support, fail-closed gate."""

import copy

import numpy as np
import pytest
import torch

from experiments.ppo_paired_advantage_20261013 import (
    draw_first_pair,
    paired_advantage,
    paired_rollout,
    screen_gate,
    select_train_panel,
    gate_launch_allowed,
    EPOCH,
    NO_NEW_COMPUTE,
    run_gate,
)
from vehicle_task_rl.algorithms.ppo import RolloutBuffer
from tests.day.test_ppo_signal_kernel import day, fixture


def _gate_rows():
    rows = []
    for scale in (60, 80, 100):
        for day in range(4):
            for replicate in range(4):
                rows.append(dict(instance_id=f"train-{scale}-{day:03d}", scale=scale,
                                 replicate=replicate, complete=True, original_complete=True,
                                 alternative_complete=True, original_makespan=700.,
                                 alternative_makespan=700., original_tardiness=10.,
                                 alternative_tardiness=(11. if day == 0 and replicate == 0 else 10.),
                                 original_action=[0, 0], alternative_action=[0, 1]))
    return rows


def test_first_draws_use_same_policy_and_allow_a_tie():
    # A one-action distribution must produce equal independent draws, not resample.
    assert draw_first_pair(torch.tensor([1.]), 99) == (0, 0)
    two = [draw_first_pair(torch.tensor([1., 1.]), seed) for seed in range(20)]
    assert any(a == b for a, b in two)
    assert any(a != b for a, b in two)
    assert two == [draw_first_pair(torch.tensor([1., 1.]), seed) for seed in range(20)]


def test_paired_advantage_is_signed_cost_difference_and_rejects_nonfinite():
    assert paired_advantage(20., 25.) == pytest.approx(5. / 1791.9045708233343)
    assert paired_advantage(20., 20.) == 0.
    for value in (float("nan"), -1.):
        with pytest.raises(ValueError):
            paired_advantage(value, 20.)


def test_gate_requires_predeclared_train_panel_and_non_ties_across_days_scales():
    rows = _gate_rows()
    assert screen_gate(rows)["passed"] is False
    for scale, day in ((60, 0), (60, 1), (80, 0), (100, 0)):
        row = next(x for x in rows if x["scale"] == scale and x["instance_id"].endswith(f"{day:03d}") and x["replicate"] == 0)
        row["alternative_tardiness"] = 11.
    result = screen_gate(rows)
    assert result["passed"] is True
    assert result["non_tie_pairs"] == 4
    assert result["informative_days"] == 4
    duplicate = copy.deepcopy(rows)
    duplicate[-1] = duplicate[0]
    with pytest.raises(ValueError):
        screen_gate(duplicate)
    unsafe = copy.deepcopy(rows)
    unsafe[0]["alternative_makespan"] = 720.01
    with pytest.raises(ValueError):
        screen_gate(unsafe)


def test_full_pair_is_reproducible_unfiltered_and_does_not_mutate_model_rng():
    torch.set_num_threads(1)
    day_instance = day("train-60-000", n=2)
    model, schema, _ = fixture(n=2)
    model.eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.get_rng_state().clone()
    first = RolloutBuffer()
    a = paired_rollout(model, day_instance, schema, seed=714, buffer=first,
                       should_stop=lambda: False)
    second = RolloutBuffer()
    b = paired_rollout(model, day_instance, schema, seed=714, buffer=second,
                       should_stop=lambda: False)
    assert a == b
    assert len(first) == len(second) == day_instance.n_tasks
    assert sum(x.done for x in first.entries) == 1
    assert a["original_makespan"] <= 720 and a["alternative_makespan"] <= 720
    assert a["filtered_candidates"] == 0
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert torch.equal(torch.get_rng_state(), rng)
    assert np.isfinite(a["raw_advantage"])


def test_panel_selection_is_fixed_train_only_and_gate_does_not_extend_window():
    bank = [day(f"train-{scale}-{i:03d}", n=scale)
            for scale in (60, 80, 100) for i in range(5)]
    selected = select_train_panel(bank)
    assert [x.instance_id for x in selected] == [
        f"train-{scale}-{i:03d}" for scale in (60, 80, 100) for i in range(4)]
    assert gate_launch_allowed({"passed": True, "test_days_read": False}, now=EPOCH + 1)
    with pytest.raises(TimeoutError):
        gate_launch_allowed({"passed": True, "test_days_read": False}, now=NO_NEW_COMPUTE)
    with pytest.raises(ValueError):
        gate_launch_allowed({"passed": False, "test_days_read": False}, now=EPOCH + 1)


def test_gate_refuses_second_attempt_before_reading_any_input(tmp_path):
    output = tmp_path / "results/ppo_paired_advantage_20261013"
    output.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        run_gate(tmp_path)
