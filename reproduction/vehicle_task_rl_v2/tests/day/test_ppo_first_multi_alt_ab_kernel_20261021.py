"""The changed first credit must not recenter later effective PPO targets."""

import importlib
import copy

import numpy as np
import pytest
import torch

from tests.day.test_ppo_signal_kernel import day, fixture


def test_effective_later_actor_targets_equal_mc_only_normalization():
    kernel = importlib.import_module("experiments.ppo_first_multi_alt_ab_kernel_20261021")
    mc = np.array([2., 4., 5., 8., 11.], dtype=np.float64)
    treatment = mc.copy()
    treatment[0] = -10.
    treatment[3] = 20.
    result = kernel.normalize_first_credit(treatment, mc, first_indices=(0, 3),
                                           device="cpu")
    reference = torch.as_tensor(mc, dtype=torch.float32)
    expected = (reference - reference.mean()) / reference.std(unbiased=False)
    assert torch.equal(result[[1, 2, 4]], expected[[1, 2, 4]])
    assert not torch.equal(result[[0, 3]], expected[[0, 3]])
    assert torch.isfinite(result).all()
    with pytest.raises(ValueError):
        kernel.normalize_first_credit(treatment, mc[:4], first_indices=(0, 3),
                                      device="cpu")
    with pytest.raises(ValueError):
        kernel.normalize_first_credit(treatment, mc, first_indices=(0,), device="cpu")


def test_real_collector_preserves_original_mc_advantages_and_critic_targets():
    core = importlib.import_module("experiments.ppo_first_multi_alt_ab_core_20261021")
    parent, schema, _ = fixture(n=2)
    bank = (day("train-60-000", n=2),)
    control, control_rows = core.collect_days(parent, bank, schema, (0,),
                                              seed=17101701, ordinal=0, arm="control")
    treated, treatment_rows = core.collect_days(parent, bank, schema, (0,),
                                                seed=17101701, ordinal=0, arm="treatment")
    assert len(control) == len(treated) == 2
    assert np.array_equal(control.returns, treated.returns)
    assert np.array_equal(control.advantages, treated.mc_advantages)
    assert treated.first_indices == (0,)
    assert np.array_equal(treated.advantages[1:], treated.mc_advantages[1:])
    assert treated.advantages[0] == treatment_rows[0]["raw_advantage"]
    assert control_rows[0]["original_actions"] == treatment_rows[0]["original_actions"]


def test_mc_reference_kernel_matches_original_ppo_when_no_first_credit_changes():
    core = importlib.import_module("experiments.ppo_first_multi_alt_ab_core_20261021")
    kernel = importlib.import_module("experiments.ppo_first_multi_alt_ab_kernel_20261021")
    original = importlib.import_module("experiments.ppo_progress_kernel_20261009")
    parent, schema, _ = fixture(n=2)
    buffer, _ = core.collect_days(parent, (day("train-60-000", n=2),), schema,
                                  (0,), seed=17101701, ordinal=0, arm="control")
    models = [copy.deepcopy(parent), copy.deepcopy(parent)]
    optimizers = [torch.optim.Adam(model.parameters(), lr=3e-5) for model in models]
    params = {"order_mode": "random", "top_k": 5, "clip_ratio": .2,
              "entropy_coefficient": .01, "value_coefficient": .5,
              "max_grad_norm": .5, "epochs": 4, "minibatch_size": 32,
              "action_time_features": True, "target_kl": .02,
              "full_buffer_diagnostics": True}
    a = original.ProgressPPO(models[0], optimizers[0], schema, **params)
    b = kernel.FirstCreditPPO(models[1], optimizers[1], schema, **params)
    torch.manual_seed(191)
    first = a.update(buffer)
    torch.manual_seed(191)
    second = b.update(buffer)
    for key in first:
        assert second[key] == pytest.approx(first[key], rel=0, abs=1e-7), key
    assert second["mc_reference_normalization"] == 1.
    assert second["later_effective_target_delta_max"] == 0.
    assert all(torch.equal(models[0].state_dict()[key], models[1].state_dict()[key])
               for key in models[0].state_dict())


def test_first_credit_actually_changes_treatment_update_without_changing_returns():
    core = importlib.import_module("experiments.ppo_first_multi_alt_ab_core_20261021")
    kernel = importlib.import_module("experiments.ppo_first_multi_alt_ab_kernel_20261021")
    original = importlib.import_module("experiments.ppo_progress_kernel_20261009")
    parent, schema, _ = fixture(n=2)
    control_buffer, _ = core.collect_days(parent, (day("train-60-000", n=2),), schema,
                                          (0,), seed=17101701, ordinal=0, arm="control")
    treatment_buffer = copy.deepcopy(control_buffer)
    treatment_buffer.advantages = control_buffer.advantages.copy()
    treatment_buffer.advantages[0] += 10.
    assert np.array_equal(treatment_buffer.returns, control_buffer.returns)
    assert np.array_equal(treatment_buffer.advantages[1:], control_buffer.advantages[1:])
    models = [copy.deepcopy(parent), copy.deepcopy(parent)]
    optimizers = [torch.optim.Adam(model.parameters(), lr=3e-5) for model in models]
    params = {"order_mode": "random", "top_k": 5, "clip_ratio": .2,
              "entropy_coefficient": .01, "value_coefficient": .5,
              "max_grad_norm": .5, "epochs": 4, "minibatch_size": 32,
              "action_time_features": True, "target_kl": .02,
              "full_buffer_diagnostics": True}
    control = original.ProgressPPO(models[0], optimizers[0], schema, **params)
    treatment = kernel.FirstCreditPPO(models[1], optimizers[1], schema, **params)
    torch.manual_seed(191)
    control_stats = control.update(control_buffer)
    torch.manual_seed(191)
    treatment_stats = treatment.update(treatment_buffer)
    assert control_stats["optimized_transitions"] > 0
    assert treatment_stats["optimized_transitions"] > 0
    assert treatment_stats["later_effective_target_delta_max"] == 0.
    assert any(not torch.equal(models[0].state_dict()[key], models[1].state_dict()[key])
               for key in models[0].state_dict())
