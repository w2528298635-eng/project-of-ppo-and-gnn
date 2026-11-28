"""Frozen wall-clock, identity and three-way scientific screen."""

from importlib import import_module
import json
import os

import pytest


def stage():
    return import_module("experiments.ppo_successor_breadth_20261030")


def test_adopts_only_original_approved_budget_without_reset():
    approved = {"stage": "ppo_successor_breadth_20261030",
                "epoch": 1793296307, "deadline": 1793339507,
                "no_new_compute": 1793335907, "total_seconds": 43200,
                "sessions": 0, "owner": None, "status": "planning"}
    assert stage().authorized_budget(approved, now=1793297000)["epoch"] == 1793296307
    with pytest.raises(ValueError):
        stage().authorized_budget(dict(approved, epoch=1793297000), now=1793297001)
    with pytest.raises(ValueError):
        stage().authorized_budget(dict(approved, sessions=1), now=1793297001)
    with pytest.raises(TimeoutError):
        stage().authorized_budget(approved, now=1793335907)


def _endpoint(ids, tardiness):
    return {"days": [
        {"instance_id": identifier, "total_tardiness": tardiness,
         "complete": True, "makespan": 700., "blocked_candidate_count": 0,
         "actions": [[0, index] for index in range(int(identifier.split("-")[1]))]}
        for identifier in ids],
        "total_tardiness": len(ids) * tardiness}


def _endpoints(base, selected):
    ids = {
        "train30": [f"train-{scale}-{index:03d}" for scale in (60, 80, 100)
                    for index in range(10)],
        "selection15": [f"validation-{scale}-{index:03d}" for scale in (60, 80, 100)
                        for index in range(5)],
        "gate30": [f"validation-{scale}-{index:03d}" for scale in (60, 80, 100)
                   for index in range(5, 15)]}
    return {"baseline": {key: _endpoint(names, base) for key, names in ids.items()},
            "selected": {key: _endpoint(names, selected) for key, names in ids.items()}}


def test_cross_arm_gate_requires_gain_over_all_three_references():
    # K16 can beat BC4 but still fail if K5 trained or its own K16 update0 wins.
    control = _endpoints(10., 9.8)
    treatment = _endpoints(10.1, 9.5)
    result = stage().cross_screen(control, treatment, chosen_update=20)
    assert result["passed"] is True
    assert set(result["comparisons"]) == {"bc4_k5", "trained_k5", "k16_update0"}
    assert result["comparisons"]["trained_k5"]["gate_gain_percent"] > 2
    not_best = _endpoints(10.1, 9.9)
    assert stage().cross_screen(control, not_best, chosen_update=20)["passed"] is False
    assert stage().cross_screen(control, treatment, chosen_update=0)["passed"] is False


def test_publication_requires_real_session_and_both_complete_arms():
    evidence = {"session_id": 123, "coordinator_pid": 456,
                "returncode": 0, "budget_elapsed": 10000.,
                "now": 1793306307, "deadline": 1793339507,
                "source_unchanged": True, "inputs_unchanged": True,
                "parent_unchanged": True, "protected_unchanged": True,
                "prior_unchanged": True, "claims_clear": True,
                "arms": {name: {"updates": 100, "candidates": 6,
                                "owner_exit0": True, "descendants_exited": True,
                                "finite66": True, "complete720": True,
                                "test_read": False}
                         for name in ("k5", "k16")}}
    assert stage().publication_gate(evidence, observed_session=123,
                                    observed_pid=456, observed_returncode=0)
    with pytest.raises(ValueError):
        stage().publication_gate(evidence, observed_session=999,
                                 observed_pid=456, observed_returncode=0)
    with pytest.raises(ValueError):
        stage().publication_gate({**evidence, "arms": {"k5": evidence["arms"]["k5"]}},
                                 observed_session=123, observed_pid=456,
                                 observed_returncode=0)
    with pytest.raises(ValueError):
        stage().publication_gate({**evidence, "budget_elapsed": 43200.},
                                 observed_session=123, observed_pid=456,
                                 observed_returncode=0)
    with pytest.raises(ValueError):
        stage().publication_gate({**evidence, "now": evidence["deadline"]},
                                 observed_session=123, observed_pid=456,
                                 observed_returncode=0)


def test_prior_inventory_includes_old_fullpool_artifacts_but_excludes_new_stage_and_test_bytes(tmp_path):
    old_result = tmp_path / "results/ppo_fullpool_longrun_20261024/final.json"
    old_checkpoint = tmp_path / "checkpoints/ppo_fullpool_longrun_20261024/final.pt"
    old_control = tmp_path / "diagnostics/ppo_fullpool_longrun_20261024/budget.json"
    new_result = tmp_path / "results/ppo_successor_breadth_20261030/new.json"
    test_bytes = tmp_path / "results/routing/test-001.json"
    for path in (old_result, old_checkpoint, old_control, new_result, test_bytes):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("sealed", encoding="utf-8")
    prior = set(stage().prior_paths(tmp_path))
    assert {old_result, old_checkpoint, old_control} <= prior
    assert new_result not in prior
    assert test_bytes not in prior


def test_stale_coordinator_claim_is_reclaimed_only_under_exclusive_guard(tmp_path, monkeypatch):
    folder = tmp_path / "diagnostics/ppo_successor_breadth_20261030"
    folder.mkdir(parents=True)
    (folder / "coordinator.claim").write_text(
        json.dumps({"pid": 42, "created_utc": 1.0, "nonce": "old"}), encoding="utf-8")

    def check(pid, created):
        assert (folder / "coordinator.reclaim.lockdir").is_dir()
        return False

    monkeypatch.setattr(stage(), "_same_process_still_active", check)
    monkeypatch.setattr(stage(), "_process_start_utc", lambda pid: 100.)
    claim = stage()._claim_coordinator(folder)
    assert claim["pid"] == os.getpid()
    assert json.loads((folder / "coordinator.claim").read_text(encoding="utf-8")) == claim
    assert not (folder / "coordinator.reclaim.lockdir").exists()
    assert len(list(folder.glob("coordinator-closed-*.json"))) == 1


def test_finalizer_claim_is_single_use_even_after_claim_cleanup(tmp_path):
    first = stage().claim_finalizer(tmp_path, session=123, coordinator_pid=456)
    assert first["session"] == 123
    (tmp_path / "finalize.claim").unlink()
    with pytest.raises(FileExistsError):
        stage().claim_finalizer(tmp_path, session=123, coordinator_pid=456)


def test_owned_worker_ack_must_match_all_three_distinct_processes():
    identity = {"pid": 11, "launcher_pid": 12, "supervisor_pid": 13,
                "token": "nonce"}
    request = {"supervisor_pid": 13, "token": "nonce"}
    assert stage().verify_ack(identity, request, {"pid": 11, "token": "nonce"})
    with pytest.raises(ValueError):
        stage().verify_ack({**identity, "launcher_pid": 11}, request,
                           {"pid": 11, "token": "nonce"})
    with pytest.raises(ValueError):
        stage().verify_ack(identity, request, {"pid": 11, "token": "other"})
