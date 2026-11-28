"""A full-pool PPO run must use all TRAIN days and honest validation gates."""

from collections import Counter
from dataclasses import replace
import importlib
import math

import pytest
import torch

from tests.day.test_ppo_signal_kernel import day, fixture
from vehicle_task_rl.algorithms.ppo import RolloutBuffer
from vehicle_task_rl.domain import DatasetSplit


def core():
    return importlib.import_module("experiments.ppo_fullpool_longrun_core_20261023")


def test_schedule_covers_every_train_day_five_or_six_times():
    plan = core().schedule(24102301)
    assert len(plan) == 1600
    assert plan == core().schedule(24102301)
    assert set(plan) == set(range(300))
    assert Counter(Counter(plan).values()) == {5: 200, 6: 100}
    assert len([plan[index:index + 16] for index in range(0, 1600, 16)]) == 100
    assert core().schedule(24102302) != plan


def test_complete_collector_uses_original_actions_only_and_mc_targets():
    torch.set_num_threads(1)
    sample = day("train-60-000", n=4)
    model, schema, _ = fixture(n=4)
    buffer, rows = core().collect_complete(
        model, (sample,), schema, (0,), seed=24102301, ordinal=0,
        should_stop=lambda: False)
    assert isinstance(buffer, RolloutBuffer)
    assert len(buffer) == 4 and len(rows) == 1
    assert rows[0]["instance_id"] == sample.instance_id
    assert rows[0]["complete"] is True
    assert rows[0]["makespan"] <= 720
    assert rows[0]["filtered_candidates"] == 0
    assert sorted(pair[1] for pair in rows[0]["actions"]) == list(range(4))
    assert math.isfinite(rows[0]["total_tardiness"])
    assert len(buffer.advantages) == len(buffer.returns) == 4
    assert sum(entry.done for entry in buffer.entries) == 1


def test_collector_rejects_nontrain_and_incomplete_request():
    sample = day("train-60-000", n=4)
    model, schema, _ = fixture(n=4)
    with pytest.raises(ValueError):
        core().collect_complete(model, (sample,), schema, (), seed=24102301,
                                ordinal=0, should_stop=lambda: False)
    with pytest.raises(TimeoutError):
        core().collect_complete(model, (sample,), schema, (0,), seed=24102301,
                                ordinal=0, should_stop=lambda: True)


def test_fresh_ppo_uses_bc_weights_without_sharing_optimizer_or_parameters():
    parent, schema, _ = fixture(n=4)
    arm = core().make_ppo(parent, schema)
    assert arm["model"] is not parent
    assert arm["optimizer"].state == {}
    assert arm["optimizer"].param_groups[0]["lr"] == 3e-5
    assert arm["ppo"].order_mode == "progress_balanced"
    assert arm["ppo"].target_kl == .02
    assert all(torch.equal(a, b) for a, b in
               zip(parent.parameters(), arm["model"].parameters()))
    assert all(a.data_ptr() != b.data_ptr() for a, b in
               zip(parent.parameters(), arm["model"].parameters()))


def test_greedy_evaluation_rejects_test_day_and_certifies_train_day():
    torch.set_num_threads(1)
    sample = day("train-60-000", n=4)
    model, schema, _ = fixture(n=4)
    result = core().evaluate(model, (sample,), schema)
    assert len(result["days"]) == 1
    assert result["days"][0]["instance_id"] == sample.instance_id
    assert result["days"][0]["makespan"] <= 720
    with pytest.raises(ValueError):
        core().evaluate(model, (replace(sample, split=DatasetSplit.TEST),), schema)


def test_checkpoint_choice_uses_selection_only_and_earlier_tie():
    rows = [{"update": 0, "selection_tardiness": 10., "gate_tardiness": 0.},
            {"update": 20, "selection_tardiness": 9., "gate_tardiness": 100.},
            {"update": 40, "selection_tardiness": 9., "gate_tardiness": 0.}]
    assert core().choose_checkpoint(rows) == 20
    with pytest.raises(ValueError):
        core().choose_checkpoint(rows + [{"update": 20, "selection_tardiness": 8.}])


def test_screen_requires_gate_gain_not_one_lucky_day():
    baseline = {"train30": [10.] * 30,
                "selection15": [10.] * 15,
                "gate30": [10.] * 30,
                "validation45": [10.] * 45}
    selected = {"update": 20,
                "train30": [9.9] * 30,
                "selection15": [9.9] * 15,
                "gate30": [9.7] * 30,
                "validation45": [9.9] * 15 + [9.7] * 30}
    assert core().screen(selected, baseline)["passed"] is True
    concentrated = dict(selected, gate30=[0.] + [10.1] * 29,
                        validation45=[9.9] * 15 + [0.] + [10.1] * 29)
    assert core().screen(concentrated, baseline)["passed"] is False
    too_small = dict(selected, gate30=[9.9] * 30,
                     validation45=[9.9] * 45)
    assert core().screen(too_small, baseline)["passed"] is False
    with pytest.raises(ValueError):
        core().screen(dict(selected, test=[0.]), baseline)
