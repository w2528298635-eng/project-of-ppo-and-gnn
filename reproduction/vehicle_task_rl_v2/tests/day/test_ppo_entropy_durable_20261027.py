"""Owner and publication rules for the independent durable entropy pair."""

from importlib import import_module
import json
import os

import pytest


def test_window_is_exact_twelve_hours_with_one_hour_tail():
    stage = import_module("experiments.ppo_entropy_durable_20261027")

    assert stage.validate_window(epoch=100000, deadline=143200,
                                 no_new_compute=139600, now=100001)
    with pytest.raises(ValueError, match="twelve-hour"):
        stage.validate_window(epoch=100000, deadline=143201,
                              no_new_compute=139601, now=100001)
    with pytest.raises(TimeoutError, match="expired"):
        stage.validate_window(epoch=100000, deadline=143200,
                              no_new_compute=139600, now=143200)


def test_final_positive_publication_requires_both_arms_and_actual_exit():
    stage = import_module("experiments.ppo_entropy_durable_20261027")
    evidence = {"coordinator_pid": 4321, "session_id": 55,
                "returncode": 0, "budget_elapsed": 10000.,
                "deadline": 143200, "now": 110000,
                "source_unchanged": True, "inputs_unchanged": True,
                "parent_unchanged": True, "protected_unchanged": True,
                "prior_unchanged": True, "claims_clear": True,
                "arms": {arm: {"updates": 100, "candidates": 6,
                               "owner_exit0": True, "descendants_exited": True,
                               "finite66": True, "complete720": True,
                               "test_read": False}
                         for arm in ("control_entropy_001", "zero_entropy_000")}}

    assert stage.publication_gate(evidence, observed_session=55,
                                  observed_pid=4321, observed_returncode=0)
    evidence["arms"]["zero_entropy_000"]["updates"] = 99
    with pytest.raises(ValueError, match="Both complete"):
        stage.publication_gate(evidence, observed_session=55,
                               observed_pid=4321, observed_returncode=0)
    evidence["arms"]["zero_entropy_000"]["updates"] = 100
    with pytest.raises(ValueError, match="observed"):
        stage.publication_gate(evidence, observed_session=55,
                               observed_pid=4321, observed_returncode=1)


def test_worker_cannot_begin_without_matching_parent_job_ack():
    stage = import_module("experiments.ppo_entropy_durable_20261027")
    identity = {"pid": 303, "launcher_pid": 202,
                "supervisor_pid": 101, "token": "fresh-nonce"}
    request = {"supervisor_pid": 101, "token": "fresh-nonce"}
    ack = {"pid": 303, "token": "fresh-nonce"}

    assert stage.verify_ack(identity, request, ack)
    with pytest.raises(ValueError, match="ACK"):
        stage.verify_ack(identity, request, {"pid": 303, "token": "old"})
    with pytest.raises(ValueError, match="identity"):
        stage.verify_ack({**identity, "launcher_pid": 303}, request, ack)


def test_prior_live_coordinator_cannot_be_taken_over(tmp_path, monkeypatch):
    stage = import_module("experiments.ppo_entropy_durable_20261027")
    (tmp_path / "coordinator.claim").write_text(
        json.dumps({"pid": 9876, "created_utc": 42., "nonce": "old"}),
        encoding="utf-8")
    monkeypatch.setattr(stage, "_same_process_still_active",
                        lambda pid, created: True)

    with pytest.raises(RuntimeError, match="still alive"):
        stage._claim_coordinator(tmp_path)
    assert not list(tmp_path.glob("coordinator-closed-*.json"))


def test_final_publication_claim_is_one_use_and_exclusive(tmp_path):
    stage = import_module("experiments.ppo_entropy_durable_20261027")

    first = stage.claim_finalizer(tmp_path, session=55, coordinator_pid=4321)

    assert first["session"] == 55
    with pytest.raises(FileExistsError, match="already attempted"):
        stage.claim_finalizer(tmp_path, session=56, coordinator_pid=4321)
    assert json.loads((tmp_path / "finalize.attempt.json").read_text()) == first


def test_fixed_window_config_cannot_be_extended_after_preflight(tmp_path, monkeypatch):
    stage = import_module("experiments.ppo_entropy_durable_20261027")
    diag, _, _ = stage.stage_paths(tmp_path)
    diag.mkdir(parents=True)
    config = {"run": stage.RUN, "epoch": 100000, "deadline": 143200,
              "no_new_compute": 139600, "seed": stage.core.SEED,
              "arms": stage.worker.ARM_ENTROPY,
              "parent_sha256": stage.legacy.PARENT_SHA}
    stage.atomic_json(diag / "config.json", config)
    stage.atomic_json(diag / "baseline_before.json", {})
    stage.atomic_json(diag / "input_before.json", {})
    stage.atomic_json(diag / "preflight_complete.json", {
        "config_sha256": stage.sha(diag / "config.json"),
        "baseline_sha256": stage.sha(diag / "baseline_before.json"),
        "input_sha256": stage.sha(diag / "input_before.json")})
    monkeypatch.setattr(stage.time, "time", lambda: 142000)

    assert stage._config(tmp_path, allow_tail=True) == config
    config.update(epoch=100001, deadline=143201, no_new_compute=139601)
    stage.atomic_json(diag / "config.json", config)
    with pytest.raises(ValueError, match="protocol differs"):
        stage._config(tmp_path, allow_tail=True)


def test_pending_files_are_not_a_positive_publication_without_timely_marker(tmp_path):
    stage = import_module("experiments.ppo_entropy_durable_20261027")
    output = tmp_path / "results"
    output.mkdir()
    stage.atomic_json(output / "summary.json", {
        "status": "pending_final_marker", "complete": False})
    with pytest.raises(ValueError, match="marker"):
        stage.read_complete(output, deadline=100)
    stage.atomic_json(output / "complete.json", {
        "complete": True, "deadline": 100,
        "summary_sha256": stage.sha(output / "summary.json")})
    with pytest.raises(ValueError, match="deadline"):
        stage.read_complete(output, deadline=100)


def test_complete_reader_rejects_late_atomic_rename_even_if_marker_bytes_are_old(
        tmp_path):
    stage = import_module("experiments.ppo_entropy_durable_20261027")
    output = tmp_path / "results" / stage.RUN
    output.mkdir(parents=True)
    stage.atomic_json(output / "summary.json", {"complete": False})
    stage.atomic_json(output / "aggregate_pending.json", {"complete": False})
    budget = tmp_path / "diagnostics" / stage.RUN / "budget.json"
    budget.parent.mkdir(parents=True)
    stage.atomic_json(budget, {"complete": False})
    marker = {"complete": True, "deadline": 4102444800,
              "epoch": 4102401600, "budget_elapsed": 1000.,
              "summary_sha256": stage.sha(output / "summary.json"),
              "aggregate_sha256": stage.sha(output / "aggregate_pending.json"),
              "budget_sha256": stage.sha(budget)}
    stage.atomic_json(output / "complete.json", marker)
    os.utime(output / "complete.json", (4102401700, 4102401700))
    os.utime(output, (4102444801, 4102444801))
    with pytest.raises(ValueError, match="deadline"):
        stage.read_complete(output, deadline=4102444800)


def test_complete_reader_charges_atomic_rename_against_reserved_budget(tmp_path):
    stage = import_module("experiments.ppo_entropy_durable_20261027")
    output = tmp_path / "results" / stage.RUN
    output.mkdir(parents=True)
    stage.atomic_json(output / "summary.json", {"complete": False})
    stage.atomic_json(output / "aggregate_pending.json", {"complete": False})
    budget = tmp_path / "diagnostics" / stage.RUN / "budget.json"
    budget.parent.mkdir(parents=True)
    stage.atomic_json(budget, {"complete": False})
    marker = {"complete": True, "deadline": 4102444800,
              "epoch": 4102401600, "budget_elapsed": 1000.,
              "summary_sha256": stage.sha(output / "summary.json"),
              "aggregate_sha256": stage.sha(output / "aggregate_pending.json"),
              "budget_sha256": stage.sha(budget)}
    stage.atomic_json(output / "complete.json", marker)
    os.utime(output / "complete.json", (4102401700, 4102401700))
    os.utime(output, (4102402601, 4102402601))
    with pytest.raises(ValueError, match="budget"):
        stage.read_complete(output, deadline=4102444800)
