"""The entropy pair must change only the intended PPO loss coefficient."""

import importlib
import os
from pathlib import Path
import subprocess
import sys

import pytest


def subject():
    return importlib.import_module("experiments.ppo_entropy_ab_20261024")


def test_arm_identity_has_one_scientific_difference():
    run = subject()
    control = run.arm_config("control_entropy_001")
    zero = run.arm_config("zero_entropy_000")
    assert control["entropy_coefficient"] == 0.01
    assert zero["entropy_coefficient"] == 0.0
    assert {key: value for key, value in control.items()
            if key not in ("run", "entropy_coefficient")} == {
                key: value for key, value in zero.items()
                if key not in ("run", "entropy_coefficient")}
    assert control["seed"] == zero["seed"] == 24102301
    assert control["updates"] == zero["updates"] == 100
    assert control["episodes_per_update"] == zero["episodes_per_update"] == 16
    with pytest.raises(ValueError):
        run.arm_config("unplanned_arm")


def test_active_pair_outputs_and_test_bytes_are_not_prior_inputs(tmp_path):
    run = subject()
    old = tmp_path / "results/old/receipt.json"
    pair = tmp_path / "diagnostics/ppo_entropy_ab_20261024/budget.json"
    control = tmp_path / "results/ppo_entropy_control_20261024/summary.json"
    zero = tmp_path / "checkpoints/ppo_entropy_zero_20261024/milestone.pt"
    holdout = tmp_path / "results/old/smoke-test-001.bin"
    for path in (old, pair, control, zero, holdout):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"sealed")
    paths = set(run.prior_paths(tmp_path))
    assert old in paths
    assert pair not in paths and control not in paths and zero not in paths
    assert holdout not in paths


def test_wrong_optimizer_coefficient_fails_before_update():
    run = subject()
    with pytest.raises(ValueError, match="entropy"):
        run.verify_optimizer_entropy(0.01, "zero_entropy_000")
    with pytest.raises(ValueError, match="entropy"):
        run.verify_optimizer_entropy(0.0, "control_entropy_001")
    assert run.verify_optimizer_entropy(0.0, "zero_entropy_000")


def test_activation_seals_true_entropy_in_protocol_before_optimizer(tmp_path):
    run = subject()
    old = run.legacy
    original_run, original_epoch = old.RUN, old.EPOCH
    output = tmp_path / "results/ppo_entropy_zero_20261024"
    output.mkdir(parents=True)
    with run.activate_arm(tmp_path, "zero_entropy_000"):
        assert old.RUN == "ppo_entropy_zero_20261024"
        assert old.EPOCH == 1792827900
        old.atomic_json(output / "protocol.json", {
            "run": old.RUN, "entropy_coefficient": 0.01,
            "seed": 24102301, "test_days_read": False,
            "parent_sha256": old.PARENT_SHA,
            "updates": 100, "episodes_per_update": 16})
        protocol = old._read(output / "protocol.json")
        assert protocol["entropy_coefficient"] == 0.0
        assert protocol["entropy_arm"] == "zero_entropy_000"
        assert run.verify_protocol(protocol, "zero_entropy_000")
    assert old.RUN == original_run and old.EPOCH == original_epoch
    assert old.atomic_json is run.ORIGINAL_ATOMIC_JSON


def test_protocol_wrong_arm_or_test_read_blocks_publication():
    run = subject()
    protocol = {"run": "ppo_entropy_zero_20261024", "entropy_arm": "zero_entropy_000",
                "entropy_coefficient": 0.0, "seed": 24102301,
                "test_days_read": False, "parent_sha256": run.legacy.PARENT_SHA,
                "updates": 100, "episodes_per_update": 16}
    assert run.verify_protocol(protocol, "zero_entropy_000")
    with pytest.raises(ValueError):
        run.verify_protocol({**protocol, "entropy_coefficient": 0.01}, "zero_entropy_000")
    with pytest.raises(ValueError):
        run.verify_protocol({**protocol, "test_days_read": True}, "zero_entropy_000")
    with pytest.raises(ValueError):
        run.verify_protocol({**protocol, "entropy_arm": "control_entropy_001"},
                            "zero_entropy_000")


def test_worker_identity_requires_exact_child_and_parent_nonce():
    run = subject()
    row = {"actual_pid": 123, "parent_pid": 456, "nonce": "n", "arm": "zero_entropy_000"}
    assert run.verify_worker_identity(row, arm="zero_entropy_000", child_pid=123,
                                      parent_pid=456, nonce="n")
    for bad in ({**row, "actual_pid": 124}, {**row, "parent_pid": 455},
                {**row, "nonce": "other"}, {**row, "arm": "control_entropy_001"}):
        with pytest.raises(ValueError):
            run.verify_worker_identity(bad, arm="zero_entropy_000", child_pid=123,
                                       parent_pid=456, nonce="n")


def test_owner_exit_requires_actual_zero_and_all_descendants_gone():
    run = subject()
    row = {"actual_pid": 123, "actual_returncode": 0,
           "descendants_exited": True, "forced_cleanup": False}
    assert run.verify_owner_exit(row, expected_pid=123)
    for bad in ({**row, "actual_returncode": 1},
                {**row, "descendants_exited": False},
                {**row, "forced_cleanup": True},
                {**row, "actual_pid": 124}):
        with pytest.raises(ValueError):
            run.verify_owner_exit(bad, expected_pid=123)


def test_pair_gate_requires_both_complete_and_original_window():
    run = subject()
    control = {"complete": True, "training_complete": True, "safety_verified": True,
               "formal_data_modified": False, "updates_completed": 100}
    zero = dict(control)
    assert run.pair_ready(control, zero, now=run.EPOCH + 1000,
                          claims_clear=True)
    for bad in ({**zero, "complete": False}, {**zero, "updates_completed": 99},
                {**zero, "safety_verified": False}):
        with pytest.raises(ValueError):
            run.pair_ready(control, bad, now=run.EPOCH + 1000, claims_clear=True)
    with pytest.raises(TimeoutError):
        run.pair_ready(control, zero, now=run.DEADLINE - 1199, claims_clear=True)
    with pytest.raises(ValueError):
        run.pair_ready(control, zero, now=run.EPOCH + 1000, claims_clear=False)


def _endpoint(split, n_per_scale, first, tardiness):
    days = []
    for scale in (60, 80, 100):
        for index in range(first, first + n_per_scale):
            days.append({"instance_id": f"{split}-{scale}-{index:03d}",
                         "total_tardiness": tardiness, "complete": True,
                         "blocked_candidate_count": 0, "makespan": 700.,
                         "actions": [[0, task] for task in range(scale)]})
    return {"days": days, "total_tardiness": tardiness * len(days)}


def _arm_endpoints(selected_tardiness):
    return {"baseline": {
        "train30": _endpoint("train", 10, 0, 100.),
        "selection15": _endpoint("validation", 5, 0, 100.),
        "gate30": _endpoint("validation", 10, 5, 100.)},
        "selected": {
            "train30": _endpoint("train", 10, 0, selected_tardiness),
            "selection15": _endpoint("validation", 5, 0, selected_tardiness),
            "gate30": _endpoint("validation", 10, 5, selected_tardiness)}}


def test_pair_screen_uses_same_bc4_days_and_both_frozen_choices():
    run = subject()
    control, zero = _arm_endpoints(95.), _arm_endpoints(80.)
    screen = run.pair_screen(control, zero, control_update=20, zero_update=40)
    assert screen["passed"] is True
    assert screen["zero_vs_control"]["gate_gain_percent"] == pytest.approx(15.7894736842)
    assert screen["zero_vs_bc4"]["gate_gain_percent"] == pytest.approx(20.)
    changed = _arm_endpoints(80.)
    changed["baseline"]["gate30"]["days"][0]["total_tardiness"] = 101.
    changed["baseline"]["gate30"]["total_tardiness"] += 1.
    with pytest.raises(ValueError):
        run.pair_screen(control, changed, control_update=20, zero_update=40)
    assert run.pair_screen(control, zero, control_update=20,
                           zero_update=0)["passed"] is False


def test_pair_summary_is_last_and_fault_retracts_comparison(tmp_path):
    run = subject()
    stage, output = run.stage_paths(tmp_path)
    stage.mkdir(parents=True)
    output.mkdir(parents=True)
    budget = run.planned_budget(run.RUN)
    budget.update(status="pending_coordinator_exit", sessions=1,
                  elapsed_seconds=100.)
    run.legacy.atomic_json(stage / "budget.json", budget)
    run.legacy.atomic_json(output / "summary.json", {
        "status": "verified_pending_coordinator_exit", "complete": False})
    with pytest.raises(RuntimeError):
        run.commit_pair(stage, output, {"passed": True}, elapsed=1300.,
                        before_summary=lambda: (_ for _ in ()).throw(RuntimeError("fault")))
    assert run.legacy._read(output / "summary.json")["complete"] is False
    assert "aggregate" not in run.legacy._read(output / "summary.json")


def test_coordinator_exit_gate_rejects_file_only_or_active_pid():
    run = subject()
    row = {"actual_pid": 777, "returncode": 0, "nonce": "n",
           "session_id": 888}
    assert run.coordinator_exit_gate(row, observed_pid=777,
                                     observed_session=888, observed_returncode=0,
                                     nonce="n", process_alive=False)
    with pytest.raises(ValueError):
        run.coordinator_exit_gate(row, observed_pid=777, observed_session=888,
                                  observed_returncode=0, nonce="n",
                                  process_alive=True)
    with pytest.raises(ValueError):
        run.coordinator_exit_gate(row, observed_pid=777, observed_session=889,
                                  observed_returncode=0, nonce="n",
                                  process_alive=False)


@pytest.mark.skipif(os.name != "nt", reason="Windows Job containment")
def test_actual_python_handle_can_be_bound_to_private_job_before_work():
    run = subject()
    child = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(1)"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    job = None
    try:
        job = run.OwnedWindowsJob(child._handle)
        assert job.active() == 1
        assert child.wait(timeout=5.) == 0
        assert job.active() == 0
    finally:
        if job is not None:
            if job.active():
                job.terminate()
            job.close()
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=5.)


def test_arm_artifact_seal_detects_later_receipt_or_checkpoint_tampering(tmp_path):
    run = subject()
    stage, output = run.stage_paths(tmp_path, "control_entropy_001")
    checkpoint = tmp_path / "checkpoints/ppo_entropy_control_20261024/milestone-0020/model.pt"
    receipt = output / "updates/update-0020.json"
    for path in (stage / "budget.json", receipt, checkpoint):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"original")
    manifest = run.seal_arm_artifacts(tmp_path, "control_entropy_001")
    assert run.verify_arm_artifacts(tmp_path, "control_entropy_001", manifest)
    receipt.write_bytes(b"changed")
    with pytest.raises(ValueError):
        run.verify_arm_artifacts(tmp_path, "control_entropy_001", manifest)
    receipt.write_bytes(b"original")
    checkpoint.unlink()
    with pytest.raises(ValueError):
        run.verify_arm_artifacts(tmp_path, "control_entropy_001", manifest)
