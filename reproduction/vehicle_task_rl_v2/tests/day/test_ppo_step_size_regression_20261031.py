"""Frozen window, authenticated owner and three-baseline LR screen."""

from copy import deepcopy
from importlib import import_module
import json
import os

import pytest

from tests.day.test_ppo_successor_breadth_20261030 import _endpoints


def stage():
    return import_module("experiments.ppo_step_size_20261031")


def test_adopts_only_confirmed_twelve_hour_budget_without_reset():
    approved = {"stage": "ppo_step_size_20261031",
                "epoch": 1793431112, "deadline": 1793474312,
                "no_new_compute": 1793470712, "total_seconds": 43200,
                "sessions": 0, "owner": None, "status": "planning"}
    assert stage().authorized_budget(approved, now=1793431200)["epoch"] == 1793431112
    with pytest.raises(ValueError):
        stage().authorized_budget(dict(approved, epoch=1793431200), now=1793431201)
    with pytest.raises(ValueError):
        stage().authorized_budget(dict(approved, sessions=1), now=1793431201)
    with pytest.raises(TimeoutError):
        stage().authorized_budget(approved, now=1793470712)


def test_low_lr_must_beat_control_and_bc_on_train_and_robust_gate():
    control = _endpoints(10., 9.8)
    low = _endpoints(10., 9.5)
    screen = stage().cross_screen(control, low, chosen_update=20)
    assert screen["passed"] is True
    assert set(screen["comparisons"]) == {"bc4_k5", "control_lr3e5"}
    assert all(row["gate_gain_percent"] >= 2 for row in
               screen["comparisons"].values())
    assert stage().cross_screen(control, _endpoints(10., 9.9),
                                chosen_update=20)["passed"] is False
    assert stage().cross_screen(control, low, chosen_update=0)["passed"] is False


def test_one_best_gate_day_cannot_carry_the_comparison():
    control = _endpoints(10., 9.8)
    low = _endpoints(10., 9.9)
    low = deepcopy(low)
    low["selected"]["gate30"]["days"][0]["total_tardiness"] = 0.
    low["selected"]["gate30"]["total_tardiness"] = 29 * 9.9
    result = stage().cross_screen(control, low, chosen_update=20)
    assert result["comparisons"]["control_lr3e5"]["gate_gain_percent"] >= 2
    assert result["comparisons"]["control_lr3e5"][
        "gate_gain_excluding_best_day_minutes"] < 0
    assert result["passed"] is False


def test_differing_initial_bc_endpoints_fail_closed():
    with pytest.raises(ValueError, match="baseline"):
        stage().cross_screen(_endpoints(10., 9.8), _endpoints(10.1, 9.5),
                             chosen_update=20)


def complete_evidence():
    return {"session_id": 123, "coordinator_pid": 456,
            "returncode": 0, "budget_elapsed": 10000.,
            "now": 1793441112, "deadline": 1793474312,
            "source_unchanged": True, "inputs_unchanged": True,
            "parent_unchanged": True, "protected_unchanged": True,
            "prior_unchanged": True, "claims_clear": True,
            "arms": {name: {"updates": 100, "candidates": 6,
                            "owner_exit0": True, "launcher_exit0": True,
                            "descendants_exited": True,
                            "forced_cleanup": False, "finite66": True,
                            "complete720": True, "test_read": False}
                     for name in ("control_lr3e5", "low_lr1e5")}}


def test_publication_requires_actual_exit_and_two_complete_safe_arms():
    evidence = complete_evidence()
    assert stage().publication_gate(evidence, observed_session=123,
                                    observed_pid=456, observed_returncode=0)
    for altered, session, pid, code in (
            (evidence, 999, 456, 0),
            (evidence, 123, 999, 0),
            (evidence, 123, 456, 1),
            ({**evidence, "budget_elapsed": 43200.}, 123, 456, 0),
            ({**evidence, "now": evidence["deadline"]}, 123, 456, 0),
            ({**evidence, "arms": {"control_lr3e5":
                                   evidence["arms"]["control_lr3e5"]}},
             123, 456, 0)):
        with pytest.raises(ValueError):
            stage().publication_gate(altered, observed_session=session,
                                     observed_pid=pid, observed_returncode=code)
    for field, bad in (("launcher_exit0", False), ("descendants_exited", False),
                       ("forced_cleanup", True), ("complete720", False),
                       ("finite66", False), ("test_read", True)):
        altered = deepcopy(evidence)
        altered["arms"]["low_lr1e5"][field] = bad
        with pytest.raises(ValueError):
            stage().publication_gate(altered, observed_session=123,
                                     observed_pid=456, observed_returncode=0)


def test_prior_inventory_excludes_only_new_stage_and_test_bytes(tmp_path):
    old_result = tmp_path / "results/ppo_successor_breadth_20261030/final.json"
    old_checkpoint = tmp_path / "checkpoints/ppo_successor_breadth_20261030/final.pt"
    old_control = tmp_path / "diagnostics/ppo_successor_breadth_20261030/budget.json"
    new_result = tmp_path / "results/ppo_step_size_20261031/new.json"
    test_bytes = tmp_path / "results/routing/test-001.json"
    for path in (old_result, old_checkpoint, old_control, new_result, test_bytes):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("sealed", encoding="utf-8")
    prior = set(stage().prior_paths(tmp_path))
    assert {old_result, old_checkpoint, old_control} <= prior
    assert new_result not in prior
    assert test_bytes not in prior


def test_owned_ack_requires_matching_nonce_and_distinct_processes():
    identity = {"pid": 11, "launcher_pid": 12, "supervisor_pid": 13,
                "token": "nonce"}
    request = {"supervisor_pid": 13, "token": "nonce"}
    assert stage().verify_ack(identity, request, {"pid": 11, "token": "nonce"})
    with pytest.raises(ValueError):
        stage().verify_ack({**identity, "launcher_pid": 11}, request,
                           {"pid": 11, "token": "nonce"})
    with pytest.raises(ValueError):
        stage().verify_ack(identity, request, {"pid": 11, "token": "other"})


def test_finalizer_claim_is_one_use_even_after_claim_cleanup(tmp_path):
    first = stage().claim_finalizer(tmp_path, session=123, coordinator_pid=456)
    assert first["session"] == 123
    (tmp_path / "finalize.claim").unlink()
    with pytest.raises(FileExistsError):
        stage().claim_finalizer(tmp_path, session=123, coordinator_pid=456)


def test_live_coordinator_claim_cannot_be_reclaimed(tmp_path, monkeypatch):
    folder = tmp_path / "diagnostics/ppo_step_size_20261031"
    folder.mkdir(parents=True)
    claim = {"pid": 42, "created_utc": 1.0, "nonce": "original"}
    (folder / "coordinator.claim").write_text(
        json.dumps(claim), encoding="utf-8")
    monkeypatch.setattr(stage(), "_same_process_still_active", lambda pid, created: True)
    with pytest.raises(RuntimeError, match="still alive"):
        stage()._claim_coordinator(folder)
    assert json.loads((folder / "coordinator.claim").read_text(encoding="utf-8")) == claim
    assert not (folder / "coordinator.reclaim.lockdir").exists()


def test_new_source_list_contains_only_new_stage_code_and_tests(tmp_path):
    names = [path.name for path in stage().source_paths(tmp_path)]
    assert "ppo_step_size_adapter_20261031.py" in names
    assert "ppo_step_size_worker_20261031.py" in names
    assert "ppo_step_size_20261031.py" in names
    assert "test_ppo_step_size_20261031.py" in names

