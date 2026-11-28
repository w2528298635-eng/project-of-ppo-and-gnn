"""Only the original on-policy first actor advantage may be replaced."""

import importlib

import numpy as np
import pytest
import torch

from tests.day.test_ppo_signal_kernel import day, fixture


def _runner():
    return importlib.import_module("experiments.ppo_first_multi_alt_run_20261017")


def test_control_and_treatment_have_same_original_data_and_critic_targets():
    torch.set_num_threads(1)
    sample = day("train-60-000", n=2)
    model, schema, _ = fixture(n=2)
    control, control_rows = _runner().collect_days(
        model, (sample,), schema, (0,), seed=51, ordinal=0, arm="control")
    treatment, treatment_rows = _runner().collect_days(
        model, (sample,), schema, (0,), seed=51, ordinal=0, arm="treatment")
    assert len(control) == len(treatment) == sample.n_tasks
    assert control_rows == treatment_rows
    assert np.array_equal(control.returns, treatment.returns)
    assert np.array_equal(control.advantages[1:], treatment.advantages[1:])
    assert treatment.advantages[0] == pytest.approx(treatment_rows[0]["raw_advantage"])
    assert [entry.action_pair for entry in control.entries] == [
        entry.action_pair for entry in treatment.entries]
    assert [entry.old_log_prob for entry in control.entries] == [
        entry.old_log_prob for entry in treatment.entries]


def test_collection_refuses_nontrain_or_partial_or_foreign_arm():
    model, schema, _ = fixture(n=2)
    sample = day("train-60-000", n=2)
    for arm in ("unknown", ""):
        with pytest.raises(ValueError):
            _runner().collect_days(model, (sample,), schema, (0,), seed=1,
                                   ordinal=0, arm=arm)
    with pytest.raises(TimeoutError):
        _runner().collect_days(model, (sample,), schema, (0,), seed=1,
                               ordinal=0, arm="control", should_stop=lambda: True)
