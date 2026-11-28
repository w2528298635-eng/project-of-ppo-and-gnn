"""A new one-use window must not route workers to the expired stage."""

import importlib
from pathlib import Path


def subject():
    return importlib.import_module("experiments.ppo_entropy_window_20261026")


def test_new_window_configures_both_layers_and_restores_originals():
    run = subject()
    previous_repair = run.repair.RUN
    previous_base = run.repair.base.RUN
    restore = run.configure()
    try:
        assert run.repair.RUN == run.repair.base.RUN == "ppo_entropy_ab_window_20261026"
        assert run.repair.EPOCH == run.repair.base.EPOCH == 1792945800
        assert run.repair.DEADLINE == run.repair.base.DEADLINE == 1792989000
        assert run.repair.NO_NEW_COMPUTE == run.repair.base.NO_NEW_COMPUTE == 1792985400
        assert run.repair.base.arm_config("control_entropy_001")["run"] == "ppo_entropy_control_window_20261026"
        assert run.repair.base.arm_config("zero_entropy_000")["run"] == "ppo_entropy_zero_window_20261026"
        assert run.repair.base.arm_config("control_entropy_001")["entropy_coefficient"] == .01
        assert run.repair.base.arm_config("zero_entropy_000")["entropy_coefficient"] == 0.
        assert run.repair.base.arm_config("zero_entropy_000")["seed"] == 24102301
    finally:
        restore()
    assert run.repair.RUN == previous_repair
    assert run.repair.base.RUN == previous_base


def test_source_inventory_includes_new_frozen_files(tmp_path):
    run = subject()
    paths = run.source_paths(tmp_path)
    for relative in (
        "experiments/ppo_entropy_window_20261026.py",
        "tests/day/test_ppo_entropy_window_20261026.py",
        "docs/superpowers/specs/2026-10-26-ppo-entropy-window-design.md",
        "docs/superpowers/plans/2026-10-26-ppo-entropy-window.md",
        "experiments/ppo_entropy_launch_repair_20261024.py",
    ):
        assert tmp_path / relative in paths
    assert len(paths) == len(set(paths))


def test_prior_inventory_protects_nested_predecessor_audit_files(tmp_path):
    run = subject()
    old_stage = tmp_path / "diagnostics" / "ppo_fullpool_longrun_20261024"
    nested = old_stage / "snapshots" / "baseline_before.json"
    nested.parent.mkdir(parents=True)
    nested.write_text("{}", encoding="utf-8")
    log = old_stage / "control.stderr.log"
    log.write_text("sealed", encoding="utf-8")
    current = tmp_path / "diagnostics" / run.RUN / "current.json"
    current.parent.mkdir(parents=True)
    current.write_text("{}", encoding="utf-8")
    restore = run.configure()
    try:
        with run.repair.base.activate_arm(tmp_path, "control_entropy_001"):
            protected = run.repair.base.legacy.prior_paths(tmp_path)
    finally:
        restore()
    assert nested in protected
    assert log in protected
    assert current not in protected


def test_worker_spawn_uses_new_module_and_one_owned_wait(tmp_path, monkeypatch):
    run = subject()
    stage = tmp_path / "diagnostics" / "ppo_entropy_ab_window_20261026"
    stage.mkdir(parents=True)
    calls = []

    class FakeChild:
        pid = 123

    def fake_popen(command, **kwargs):
        calls.append((command, kwargs))
        return FakeChild()

    def fake_wait(child, identity, ack, *, arm, nonce, parent_pid, timeout):
        assert child.pid == 123
        assert identity == stage / "worker_identity_control_entropy_001.json"
        assert ack == stage / "worker_ack_control_entropy_001.json"
        assert (arm, nonce, timeout) == ("control_entropy_001", "n", 33.)
        return {"actual_pid": 456, "actual_returncode": 0,
                "launcher_pid": 123, "launcher_returncode": 0,
                "descendants_exited": True, "forced_cleanup": False}

    monkeypatch.setattr(run.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(run.repair, "wait_owned_child", fake_wait)
    restore = run.configure()
    try:
        row = run.own_child(tmp_path, "control_entropy_001", nonce="n", timeout=33.)
    finally:
        restore()
    assert row["actual_pid"] == 456
    assert len(calls) == 1
    assert calls[0][0][2:5] == ["-m", "experiments.ppo_entropy_window_20261026", "worker"]
    assert Path(calls[0][1]["cwd"]) == tmp_path
