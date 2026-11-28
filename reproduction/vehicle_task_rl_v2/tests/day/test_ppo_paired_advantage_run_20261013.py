"""Behavioral checks for the sole short A/B, without old-run mutation."""

import copy
import numpy as np
import pytest
import torch

from tests.day.test_ppo_signal_kernel import day, fixture
from experiments.ppo_paired_advantage_run_20261013 import (
    collect_paired_days, evaluate_unguarded, make_arms, publication_gate,
)


def test_actor_only_first_state_replacement_keeps_critic_targets_and_other_signals():
    model, schema, _ = fixture(n=2)
    d = day("train-60-000", n=2)
    control, rows_c = collect_paired_days(model, (d,), schema, seed=42,
                                          ordinal=0, arm="control")
    treatment, rows_t = collect_paired_days(model, (d,), schema, seed=42,
                                            ordinal=0, arm="treatment")
    assert rows_c == rows_t
    np.testing.assert_array_equal(control.returns, treatment.returns)
    np.testing.assert_array_equal(control.advantages[1:], treatment.advantages[1:])
    assert treatment.advantages[0] == pytest.approx(rows_t[0]["raw_advantage"])
    assert control.advantages[0] == pytest.approx(
        control.returns[0] - control.entries[0].old_value)


def test_arms_begin_same_frozen_bc_with_fresh_independent_optimizers():
    parent, schema, _ = fixture(n=2)
    before = copy.deepcopy(parent.state_dict())
    arms = make_arms(parent, schema)
    assert set(arms) == {"control", "treatment"}
    assert arms["control"]["model"] is not arms["treatment"]["model"]
    for arm in arms.values():
        assert arm["optimizer"].state == {}
        assert arm["counts"] == [0] * 12
        assert all(torch.equal(value, before[name]) for name, value in arm["model"].state_dict().items())


def test_final_greedy_evaluation_uses_unfiltered_support_and_720_check():
    model, schema, _ = fixture(n=2)
    result = evaluate_unguarded(model, (day("train-60-000", n=2),), schema)
    assert result["days"][0]["complete"] is True
    assert result["days"][0]["blocked_candidate_count"] == 0
    assert result["days"][0]["makespan"] <= 720


def test_publication_refuses_unobserved_exit_and_exhausted_original_budget():
    base = dict(status="verified_pending_exit", training_complete=True,
                safety_verified=True, formal_data_modified=False, blocks_completed=6,
                complete=False)
    with pytest.raises(ValueError):
        publication_gate(base, observed_pid=42, owner_pid=42, observed_returncode=None,
                         locks_clear=True, elapsed=5000, now=1791875000)
    with pytest.raises(TimeoutError):
        publication_gate(base, observed_pid=42, owner_pid=42, observed_returncode=0,
                         locks_clear=True, elapsed=21601, now=1791875000)
