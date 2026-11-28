"""Breaks caught: wrong complete-distribution KL and post-hoc gate leniency."""

import math
import copy
from pathlib import Path
import numpy as np

import pytest
import torch

from experiments.ppo_bc_anchor_20261013 import categorical_reference_kl, drift_gate


def test_reference_kl_uses_each_state_support_and_has_no_teacher_gradient():
    reference = torch.tensor([0., 0., 2., -2.], requires_grad=True)
    current = torch.tensor([math.log(3.), 0., 2., -2.], requires_grad=True)
    values = categorical_reference_kl(reference, current, [2, 2])
    assert values.shape == (2,)
    assert values[0].item() == pytest.approx(math.log(4 / 3) / 2, abs=1e-6)
    assert values[1].item() == pytest.approx(0., abs=1e-7)
    values.mean().backward()
    assert reference.grad is None
    assert current.grad is not None and torch.isfinite(current.grad).all()


@pytest.mark.parametrize("reference,current,counts", [
    ([0., 0.], [0., 0.], [3]),
    ([0., 0.], [0., 0.], [2, 0]),
    ([0., float("nan")], [0., 0.], [2]),
])
def test_reference_kl_rejects_wrong_support_or_nonfinite(reference, current, counts):
    with pytest.raises(ValueError):
        categorical_reference_kl(torch.tensor(reference), torch.tensor(current), counts)


def test_drift_gate_frozen_48_state_threshold_and_finiteness():
    assert drift_gate([0.06] * 48)["passed"] is True
    assert drift_gate([0.03] * 48)["passed"] is False
    assert drift_gate([0.005] * 48)["passed"] is False
    with pytest.raises(ValueError):
        drift_gate([0.06] * 47)
    with pytest.raises(ValueError):
        drift_gate([0.06] * 47 + [float("nan")])


def test_zero_anchor_matches_original_real_ppo_update():
    from experiments.ppo_bc_anchor_kernel_20261013 import AnchoredPPO
    from tests.day.test_ppo_signal_kernel import fixture, collect, assert_state_equal
    from vehicle_task_rl.algorithms.ppo import PPO

    parent, schema, _ = fixture(n=4)
    buffer = collect(parent, schema, n=4)
    buffer.finish(1., 1.)
    baseline, control = copy.deepcopy(parent), copy.deepcopy(parent)
    reference = copy.deepcopy(parent)
    options = dict(epochs=2, minibatch_size=8, target_kl=None,
                   full_buffer_diagnostics=True, clip_ratio=.2,
                   entropy_coefficient=.01, value_coefficient=.5,
                   max_grad_norm=.5, action_time_features=True)
    o1 = torch.optim.Adam(baseline.parameters(), lr=3e-5)
    o2 = torch.optim.Adam(control.parameters(), lr=3e-5)
    torch.manual_seed(714)
    state = torch.get_rng_state().clone()
    expected = PPO(baseline, o1, schema, **options).update(buffer)
    after = torch.get_rng_state().clone()
    torch.set_rng_state(state)
    actual = AnchoredPPO(control, o2, schema, reference=reference, beta=0., **options).update(buffer)
    for key, value in expected.items():
        assert actual[key] == pytest.approx(value, abs=1e-7)
    assert_state_equal(baseline.state_dict(), control.state_dict())
    assert_state_equal(o1.state_dict(), o2.state_dict())
    assert_state_equal(torch.get_rng_state(), after)
    assert actual["reference_kl"] >= 0


def test_anchor_changes_update_only_after_divergence_and_keeps_reference_frozen():
    from experiments.ppo_bc_anchor_kernel_20261013 import AnchoredPPO
    from tests.day.test_ppo_signal_kernel import fixture, collect, assert_state_equal

    parent, schema, _ = fixture(n=4)
    buffer = collect(parent, schema, n=4)
    buffer.finish(1., 1.)
    control, treated, reference = (copy.deepcopy(parent) for _ in range(3))
    original_reference = copy.deepcopy(reference.state_dict())
    options = dict(epochs=3, minibatch_size=8, target_kl=None,
                   full_buffer_diagnostics=False, action_time_features=True)
    torch.manual_seed(319)
    state = torch.get_rng_state().clone()
    zero = AnchoredPPO(control, torch.optim.Adam(control.parameters(), lr=3e-5), schema,
                       reference=reference, beta=0., **options).update(buffer)
    torch.set_rng_state(state)
    one = AnchoredPPO(treated, torch.optim.Adam(treated.parameters(), lr=3e-5), schema,
                      reference=reference, beta=1., **options).update(buffer)
    assert one["ppo_minibatches"] == zero["ppo_minibatches"] > 1
    assert one["reference_kl"] > 0
    assert any(not torch.equal(treated.state_dict()[k], control.state_dict()[k])
               for k in treated.state_dict())
    assert_state_equal(reference.state_dict(), original_reference)
    assert all(p.grad is None for p in reference.parameters())


def test_two_arms_start_from_same_bc_with_only_anchor_beta_different():
    from experiments.ppo_bc_anchor_20261013 import make_arms
    from tests.day.test_ppo_signal_kernel import fixture, assert_state_equal
    parent, schema, _ = fixture(n=4)
    arms = make_arms(parent, schema)
    assert set(arms) == {"control", "anchored"}
    assert {name: arm["ppo"].beta for name, arm in arms.items()} == {
        "control": 0., "anchored": 1.}
    for arm in arms.values():
        assert arm["counts"] == [0] * 12
        assert arm["optimizer"].state == {}
        assert_state_equal(arm["model"].state_dict(), parent.state_dict())
        assert_state_equal(arm["ppo"].reference.state_dict(), parent.state_dict())
        assert all(not p.requires_grad for p in arm["ppo"].reference.parameters())
    assert arms["control"]["model"] is not arms["anchored"]["model"]


def test_launch_refuses_failed_gate_or_exhausted_original_window():
    from experiments.ppo_bc_anchor_20261013 import launch_allowed, START, NO_NEW_COMPUTE
    assert launch_allowed({"gate": {"passed": True}, "train_only": True,
                           "test_days_read": False}, now=START + 100)
    with pytest.raises(ValueError):
        launch_allowed({"gate": {"passed": False}, "train_only": True,
                        "test_days_read": False}, now=START + 100)
    with pytest.raises(TimeoutError):
        launch_allowed({"gate": {"passed": True}, "train_only": True,
                        "test_days_read": False}, now=NO_NEW_COMPUTE)


def test_borrowed_runtime_scopes_only_this_pair_and_restores_old_sources():
    from experiments import ppo_bc_anchor_20261013 as anchor
    from experiments import ppo_actor_baseline_gain_20261010 as gain
    from experiments import ppo_progress_batch_probe_20261009 as progress
    from experiments.ppo_update_attribution import lifecycle
    before = (gain.RUN, gain.SEED, gain.NAMES, gain.make_arms,
              progress.RUN, progress.SEEDS, progress.NAMES, lifecycle.RUN)
    with anchor.borrowed_runtime():
        assert gain.RUN == progress.RUN == lifecycle.RUN == anchor.RUN
        assert progress.SEEDS == (anchor.SEED,)
        assert progress.NAMES == anchor.NAMES
        assert progress.make_arms is anchor.make_arms
    assert before == (gain.RUN, gain.SEED, gain.NAMES, gain.make_arms,
                      progress.RUN, progress.SEEDS, progress.NAMES, lifecycle.RUN)


def test_publication_requires_actual_zero_exit_and_closed_in_budget_ledger():
    from experiments.ppo_bc_anchor_20261013 import publication_gate, START, DEADLINE
    summary = {"status": "verified_pending_exit", "training_complete": True,
               "safety_verified": True, "formal_data_modified": False,
               "blocks_completed": 6, "complete": False}
    budget = {"epoch": START, "deadline": DEADLINE, "limit_seconds": 14400,
              "elapsed_seconds": 2000., "session_start_utc": None, "sessions": 1}
    assert publication_gate(summary, budget, owner_pid=123, observed_pid=123,
                            observed_returncode=0, locks_clear=True,
                            now=START+2100)["worker_exit_verified"] is True
    with pytest.raises(ValueError):
        publication_gate(summary, budget, owner_pid=123, observed_pid=123,
                         observed_returncode=1, locks_clear=True, now=START+2100)
    with pytest.raises(ValueError):
        publication_gate(summary, {**budget, "session_start_utc": START},
                         owner_pid=123, observed_pid=123, observed_returncode=0,
                         locks_clear=True, now=START+2100)
    with pytest.raises(TimeoutError):
        publication_gate(summary, budget, owner_pid=123, observed_pid=123,
                         observed_returncode=0, locks_clear=True, now=DEADLINE)


def test_source_set_is_stable_inside_borrowed_runtime():
    from experiments import ppo_bc_anchor_20261013 as anchor
    root = Path(__file__).resolve().parents[2]
    outside = anchor.source_paths(root)
    with anchor.borrowed_runtime():
        inside = anchor.source_paths(root)
    assert outside == inside
    assert root / "diagnostics" / anchor.RUN / "coordinator.py" not in inside


def test_filter_audit_replays_real_complete_day_and_rejects_corrupt_action():
    from experiments.ppo_bc_anchor_run_20261013 import guard_filter_counts
    from experiments import ppo_progress_batch_probe_20261009 as progress
    from tests.day.test_ppo_signal_kernel import fixture, day
    model, schema, _ = fixture(n=4)
    instance = day("train-probe", 4)
    endpoint = progress.evaluate_model(model, [instance], schema)
    counts = guard_filter_counts(endpoint, [instance])
    assert counts["days"] == 1
    assert type(counts["filtered_candidates"]) is int
    assert counts["filtered_candidates"] >= 0
    wrong = copy.deepcopy(endpoint)
    wrong["days"][0]["actions"][-1] = wrong["days"][0]["actions"][0]
    with pytest.raises(ValueError):
        guard_filter_counts(wrong, [instance])


def test_real_six_paired_updates_commit_only_equal_complete_day_exposure(tmp_path):
    from experiments import ppo_bc_anchor_20261013 as anchor
    from experiments import ppo_progress_batch_probe_20261009 as progress
    from tests.day.test_ppo_signal_kernel import fixture, day
    from vehicle_task_rl.models.actor_critic import HeteroActorCritic
    _, schema, graph = fixture(n=4)
    parent = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], 8, 2, 3)
    for parameter in parent.parameters():
        parameter.requires_grad_(False)
    training = [day(f"train-{i}", 4) for i in range(12)]
    validation = [day(f"val-{i}", 4) for i in range(6)]
    result = tmp_path / "result"
    checkpoints = tmp_path / "checkpoints"
    logs = []
    report = {"seed": anchor.SEED, "blocks_completed": 0}
    with anchor.borrowed_runtime():
        plan = list(progress.episode_plan(training, anchor.SEED))
        progress.run_seed(parent, training, validation, schema, report, result,
                          checkpoints, {"episode_plan": plan},
                          log=lambda event, **data: logs.append((event, data)),
                          should_stop=lambda: False)
    assert report["blocks_completed"] == 6
    assert [event for event, _ in logs] == ["matched_block"] * 6
    assert {arm: report["arms"][arm]["counts"] for arm in anchor.NAMES} == {
        arm: [8] * 12 for arm in anchor.NAMES}
    assert all(report["arms"][arm]["optimization"]["updates"] == 6
               for arm in anchor.NAMES)
    assert {arm: (checkpoints / arm / "pair-0006.pt").exists()
            for arm in anchor.NAMES} == {"control": True, "anchored": True}
