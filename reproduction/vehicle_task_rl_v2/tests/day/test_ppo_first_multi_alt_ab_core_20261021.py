"""Frozen matched A/B core: complete exposures and a single changed actor target."""

import importlib
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.day.test_ppo_signal_kernel import day, fixture
from vehicle_task_rl.domain import DatasetSplit


def _core():
    return importlib.import_module("experiments.ppo_first_multi_alt_ab_core_20261021")


def _bank():
    return tuple(SimpleNamespace(instance_id=f"train-{scale}-{index:03d}",
                                 split=DatasetSplit.TRAIN, n_tasks=scale)
                 for scale in (60, 80, 100) for index in range(4))


def test_plan_is_six_complete_matched_blocks_with_eight_exposures_per_day():
    core = _core()
    plan = core.episode_plan(_bank(), 17101701)
    assert len(plan) == 96
    assert [plan.count(index) for index in range(12)] == [8] * 12
    assert all(len(set(plan[offset:offset + 4])) == 1
               for offset in range(0, 96, 4))
    assert len(tuple(plan[offset:offset + 16] for offset in range(0, 96, 16))) == 6
    assert plan == core.episode_plan(_bank(), 17101701)
    with pytest.raises(ValueError):
        core.episode_plan(_bank()[:-1], 17101701)


def test_two_arms_start_as_independent_bc_copies_with_fresh_original_ppo():
    core = _core()
    parent, schema, _ = fixture(n=2)
    parent.requires_grad_(False)
    baseline = {key: value.detach().clone() for key, value in parent.state_dict().items()}
    arms = core.make_arms(parent, schema)
    assert set(arms) == {"control", "treatment"}
    assert all(arm["counts"] == [0] * 12 for arm in arms.values())
    assert all(arm["optimizer"].state == {} for arm in arms.values())
    assert all(arm["optimizer"].param_groups[0]["lr"] == 3e-5 for arm in arms.values())
    assert all(arm["ppo"].order_mode == "random" and arm["ppo"].epochs == 4
               and arm["ppo"].minibatch_size == 32 and arm["ppo"].target_kl == .02
               and arm["ppo"].clip_ratio == .2 and arm["ppo"].entropy_coefficient == .01
               and arm["ppo"].value_coefficient == .5 and arm["ppo"].max_grad_norm == .5
               for arm in arms.values())
    assert all(parameter.requires_grad for arm in arms.values()
               for parameter in arm["model"].parameters())
    assert all(torch.equal(arm["model"].state_dict()[key], value)
               for arm in arms.values() for key, value in baseline.items())
    assert not any(arms["control"]["model"].state_dict()[key].data_ptr() ==
                   arms["treatment"]["model"].state_dict()[key].data_ptr()
                   for key in baseline)
    assert all(torch.equal(parent.state_dict()[key], value) for key, value in baseline.items())


def test_block_rejects_partial_or_unmatched_daily_exposure():
    core = _core()
    parent, schema, _ = fixture(n=2)
    arms = core.make_arms(parent, schema)
    for indices in ((0,) * 15, (0, 1, 0, 0) * 4):
        with pytest.raises(ValueError):
            core.train_block(arms, _bank(), schema, indices, seed=17101701, ordinal=0)
    assert all(arm["counts"] == [0] * 12 for arm in arms.values())


def test_block_refuses_valid_shape_but_wrong_frozen_plan(monkeypatch):
    core = _core()
    parent, schema, _ = fixture(n=2)
    arms = core.make_arms(parent, schema)
    frozen = core.episode_plan(_bank(), 17101701)[:16]
    other = tuple(index for index in range(12) if index not in frozen)[0]
    altered = (other,) * 4 + frozen[4:]
    monkeypatch.setattr(core, "collect_days", lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("invalid plan reached on-policy collection")))
    with pytest.raises(ValueError, match="plan"):
        core.train_block(arms, _bank(), schema, altered, seed=17101701, ordinal=0)
    assert all(arm["counts"] == [0] * 12 for arm in arms.values())


def test_failed_treatment_restores_both_arms_without_half_block(monkeypatch):
    core = _core()
    parent, schema, _ = fixture(n=2)
    arms = core.make_arms(parent, schema)
    before = {name: {key: tensor.detach().clone()
                     for key, tensor in arm["model"].state_dict().items()}
              for name, arm in arms.items()}
    class InterruptedPPO:
        def __init__(self, model, fail):
            self.model, self.fail = model, fail
        def update(self, buffer):
            with torch.no_grad():
                next(self.model.parameters()).add_(1.)
            if self.fail:
                raise TimeoutError("treatment interrupted")
            return {"ppo_minibatches": 4, "optimized_transitions": 128,
                    "unique_optimized_transitions": 32, "optimization_coverage": 1.,
                    "full_buffer_diagnostics_complete": 1,
                    "kl_early_stop": 0, "kl_trigger_batch": 0,
                    "epochs_completed": 4}
    for name, arm in arms.items():
        arm["ppo"] = InterruptedPPO(arm["model"], name == "treatment")
    class Buffer:
        def __len__(self):
            return 32
    monkeypatch.setattr(core, "collect_days", lambda *args, **kwargs:
                        (Buffer(), [
                            {"instance_id": "train-60-000", "total_tardiness": 1.}] * 16))
    with pytest.raises(TimeoutError, match="treatment interrupted"):
        core.train_block(arms, _bank(), schema,
                         core.episode_plan(_bank(), 17101701)[:16],
                         seed=17101701, ordinal=0)
    assert all(arm["counts"] == [0] * 12 for arm in arms.values())
    assert all(torch.equal(arm["model"].state_dict()[key], tensor)
               for name, arm in arms.items() for key, tensor in before[name].items())


def test_final_endpoints_are_model_only_complete_days_and_never_test():
    core = _core()
    parent, schema, _ = fixture(n=2)
    arms = core.make_arms(parent, schema)
    train = (day("train-60-000", n=2),)
    validation = (replace(day("validation-60-000", n=2), split=DatasetSplit.VALIDATION),)
    result = core.evaluate_endpoints(parent, arms, train, validation, schema)
    assert set(result) == {"initial", "arms"}
    for endpoint in (result["initial"], *(result["arms"][name] for name in core.NAMES)):
        assert [row["instance_id"] for row in endpoint["train"]["days"]] == ["train-60-000"]
        assert [row["instance_id"] for row in endpoint["validation"]["days"]] == [
            "validation-60-000"]
        assert all(row["complete"] and row["makespan"] <= 720 and
                   row["blocked_candidate_count"] == 0
                   for split in ("train", "validation") for row in endpoint[split]["days"])
    with pytest.raises(ValueError):
        core.evaluate_endpoints(parent, arms, train,
                                (replace(validation[0], split=DatasetSplit.TEST),), schema)
