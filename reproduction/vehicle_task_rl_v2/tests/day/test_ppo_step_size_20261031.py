"""New bounded K5 learning-rate stage gates."""

from importlib import import_module
import json

import pytest


def stage():
    return import_module("experiments.ppo_step_size_20261031")


def test_new_window_rejects_old_epoch_and_duplicate_owner():
    approved = {"stage": "ppo_step_size_20261031", "epoch": 1793431112,
                "deadline": 1793474312, "no_new_compute": 1793470712,
                "total_seconds": 43200, "sessions": 0, "owner": None,
                "status": "planning"}
    assert stage().authorized_budget(approved, now=1793431200)["epoch"] == 1793431112
    with pytest.raises(ValueError):
        stage().authorized_budget(dict(approved, epoch=1793327147), now=1793431200)
    with pytest.raises(ValueError):
        stage().authorized_budget(dict(approved, sessions=1), now=1793431200)


def test_closed_budget_requires_one_session_and_no_owner():
    budget = {"sessions": 1, "owner_pid": None,
              "session_start_utc": None, "status": "pending_coordinator_exit"}
    assert stage()._validate_closed_budget(budget)
    for changed in ({"owner_pid": 42}, {"sessions": 2},
                    {"sessions": 0}, {"session_start_utc": 10.},
                    {"status": "running"}):
        with pytest.raises(ValueError):
            stage()._validate_closed_budget({**budget, **changed})


def test_private_owner_and_launcher_proof_required(tmp_path, monkeypatch):
    session = tmp_path / "session"
    session.mkdir()
    identity = {"pid": 101, "launcher_pid": 102,
                "process_created_utc": 1., "launcher_created_utc": 2.}
    proof = {"owner_pid": 101, "owner_exited": True, "timed_out": False,
             "descendants_exited": True, "descendant_cleanup_required": False,
             "actual_returncode": 0, "launcher_returncode": 0,
             "returncode": 0}
    summary = {"session": "session", "actual_pid": 101,
               "actual_returncode": 0, "launcher_returncode": 0,
               "descendants_exited": True, "forced_cleanup": False}
    monkeypatch.setattr(stage(), "_same_process_still_active",
                        lambda pid, created: False)
    with pytest.raises((ValueError, FileNotFoundError)):
        stage()._verify_owned_exit(session, identity, summary)
    (session / "owner_exit.json").write_text(json.dumps(proof), encoding="utf-8")
    assert stage()._verify_owned_exit(session, identity, summary)["owner_pid"] == 101
    for bad in ({"owner_pid": 999}, {"launcher_returncode": 1},
                {"descendants_exited": False}, {"timed_out": True}):
        (session / "owner_exit.json").write_text(
            json.dumps({**proof, **bad}), encoding="utf-8")
        with pytest.raises(ValueError):
            stage()._verify_owned_exit(session, identity, summary)
    (session / "owner_exit.json").write_text(json.dumps(proof), encoding="utf-8")
    monkeypatch.setattr(stage(), "_same_process_still_active",
                        lambda pid, created: pid == 102)
    with pytest.raises(ValueError, match="active"):
        stage()._verify_owned_exit(session, identity, summary)


def test_frozen_source_inventory_includes_new_protocol_and_regression(tmp_path):
    paths = {str(path.relative_to(tmp_path)).replace("\\", "/")
             for path in stage().source_paths(tmp_path)}
    assert "docs/superpowers/specs/2026-10-31-ppo-step-size-design.md" in paths
    assert "docs/superpowers/plans/2026-10-31-ppo-step-size.md" in paths
    assert "tests/day/test_ppo_step_size_regression_20261031.py" in paths


def test_coordinator_cannot_consume_second_session():
    budget = {"status": "preflight", "sessions": 0,
              "owner_pid": None, "session_start_utc": None}
    assert stage()._require_fresh_coordinator_budget(budget)
    for changed in ({"status": "running"}, {"sessions": 1},
                    {"owner_pid": 42}, {"session_start_utc": 10.}):
        with pytest.raises(ValueError):
            stage()._require_fresh_coordinator_budget({**budget, **changed})


def test_closure_reserves_1200_seconds_and_stops_at_no_new():
    assert stage()._validate_closure_reserve(1200.) == 1200.
    with pytest.raises(ValueError):
        stage()._validate_closure_reserve(1199.)
    config = {"deadline": 5000., "no_new_compute": 1400.}
    assert stage()._owned_timeout(config, now=100.) == 1300.
    with pytest.raises(TimeoutError):
        stage()._owned_timeout(config, now=1400.)


def test_prior_inventory_covers_old_nested_snapshots_and_root_control(tmp_path):
    nested = tmp_path / "diagnostics/old_stage/snapshots/source_before.json"
    root_control = tmp_path / "diagnostics/night_budget.json"
    new_stage = tmp_path / "diagnostics/ppo_step_size_20261031/snapshots/source_before.json"
    for path in (nested, root_control, new_stage):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("sealed", encoding="utf-8")
    prior = set(stage().prior_paths(tmp_path))
    assert nested in prior
    assert root_control in prior
    assert new_stage not in prior
