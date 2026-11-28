"""Actual Windows Python owner must be Job-bound before entropy worker ACK."""

import importlib
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest


def subject():
    return importlib.import_module("experiments.ppo_entropy_launch_repair_20261024")


def test_redirector_identity_rejects_launcher_as_actual():
    run = subject()
    row = {"actual_pid": 333, "parent_pid": 555, "nonce": "n",
           "arm": "control_entropy_001"}
    assert run.verify_worker_identity(row, arm="control_entropy_001",
                                      launcher_pid=222, parent_pid=555, nonce="n") == 333
    with pytest.raises(ValueError):
        run.verify_worker_identity({**row, "actual_pid": 222},
                                   arm="control_entropy_001", launcher_pid=222,
                                   parent_pid=555, nonce="n")
    with pytest.raises(ValueError):
        run.verify_worker_identity({**row, "nonce": "wrong"},
                                   arm="control_entropy_001", launcher_pid=222,
                                   parent_pid=555, nonce="n")


@pytest.mark.parametrize("field", ["actual_returncode", "launcher_returncode",
                                   "descendants_exited", "forced_cleanup"])
def test_owner_exit_rejects_each_bad_exit_field(field):
    run = subject()
    row = {"actual_pid": 333, "actual_returncode": 0,
           "launcher_pid": 222, "launcher_returncode": 0,
           "descendants_exited": True, "forced_cleanup": False}
    row[field] = 1 if "returncode" in field else not row[field]
    with pytest.raises(ValueError):
        run.verify_owner_exit(row, expected_pid=333)


@pytest.mark.skipif(os.name != "nt", reason="Windows virtualenv redirector and Job")
def test_actual_worker_job_ack_and_both_process_exits(tmp_path):
    run = subject()
    identity, ack, marker = (tmp_path / name for name in ("identity.json", "ack.json", "ran.txt"))
    code = """
import json, os, pathlib, sys, time
identity, ack, marker = map(pathlib.Path, sys.argv[1:4])
parent, nonce, arm = int(sys.argv[4]), sys.argv[5], sys.argv[6]
row = {'actual_pid': os.getpid(), 'parent_pid': parent, 'nonce': nonce, 'arm': arm}
identity.write_text(json.dumps(row), encoding='utf-8')
until = time.monotonic() + 20
while not ack.exists() and time.monotonic() < until:
    time.sleep(.02)
if not ack.exists() or json.loads(ack.read_text(encoding='utf-8')) != row:
    sys.exit(9)
marker.write_text(str(os.getpid()), encoding='utf-8')
"""
    child = subprocess.Popen([sys.executable, "-u", "-c", code,
                              str(identity), str(ack), str(marker), str(os.getpid()),
                              "nonce", "control_entropy_001"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        row = run.wait_owned_child(
            child, identity, ack, arm="control_entropy_001",
            nonce="nonce", parent_pid=os.getpid(), timeout=30.)
        assert row["actual_pid"] == int(marker.read_text(encoding="utf-8"))
        assert row["actual_pid"] != row["launcher_pid"] == child.pid
        assert row["actual_returncode"] == row["launcher_returncode"] == 0
        assert row["descendants_exited"] is True
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=5.)


def test_new_stage_uses_distinct_identity_and_original_science(tmp_path):
    run = subject()
    restore = run.configure()
    try:
        assert run.base.RUN == "ppo_entropy_ab_launch_repair_20261024"
        assert run.base.EPOCH == 1792831200
        assert run.base.arm_config("zero_entropy_000")["entropy_coefficient"] == 0.0
        assert run.base.arm_config("control_entropy_001")["entropy_coefficient"] == 0.01
        assert run.base.arm_config("zero_entropy_000")["seed"] == 24102301
        assert (tmp_path / "experiments/ppo_entropy_launch_repair_20261024.py") in run.source_paths(tmp_path)
    finally:
        restore()


def test_unverified_owned_exit_preserves_active_accounting(tmp_path, monkeypatch):
    run = subject()
    stage = tmp_path / "diagnostics" / run.RUN
    stage.mkdir(parents=True)
    run.base.legacy.atomic_json(stage / "budget.json", {
        "status": "failed", "owner_pid": None, "session_start_utc": None,
        "elapsed_seconds": 100.0, "complete": False})
    run.base.legacy.atomic_json(stage / "coordinator_identity.json", {
        "pid": 777, "started_utc": run.EPOCH + 10})

    def already_closed(_root):
        raise run.OwnedExitUnverified("still running", actual_pid=1234,
                                      launcher_pid=5678)

    monkeypatch.setattr(run, "ORIGINAL_COORDINATE", already_closed)
    with pytest.raises(run.OwnedExitUnverified):
        run.coordinate(tmp_path)
    budget = run.base.legacy._read(stage / "budget.json")
    assert budget["status"] == "failed_unverified_owned_exit"
    assert budget["owner_pid"] == 1234
    assert budget["session_start_utc"] == run.EPOCH + 10
    assert budget["complete"] is False
    assert run.base.legacy._read(stage / "unresolved_owned_exit.claim")["actual_pid"] == 1234


@pytest.mark.skipif(os.name != "nt", reason="Windows virtualenv redirector and Job")
def test_timeout_cleanup_observes_actual_and_launcher_exit(tmp_path):
    import _winapi
    run = subject()
    identity, ack = (tmp_path / name for name in ("identity.json", "ack.json"))
    code = """
import json, os, pathlib, sys, time
identity, ack = map(pathlib.Path, sys.argv[1:3])
row = {'actual_pid': os.getpid(), 'parent_pid': int(sys.argv[3]),
       'nonce': 'timeout', 'arm': 'control_entropy_001'}
identity.write_text(json.dumps(row), encoding='utf-8')
while not ack.exists(): time.sleep(.02)
time.sleep(30)
"""
    child = subprocess.Popen([sys.executable, "-u", "-c", code,
                              str(identity), str(ack), str(os.getpid())],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    handle = None
    try:
        until = time.monotonic() + 10
        while not identity.exists() and time.monotonic() < until:
            time.sleep(.02)
        actual = run.base.legacy._read(identity)["actual_pid"]
        handle = _winapi.OpenProcess(0x00101101, False, actual)
        with pytest.raises(TimeoutError):
            run.wait_owned_child(child, identity, ack, arm="control_entropy_001",
                                 nonce="timeout", parent_pid=os.getpid(), timeout=1.5)
        assert _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_OBJECT_0
        assert child.poll() is not None
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=5.)
        if handle is not None:
            _winapi.CloseHandle(handle)


@pytest.mark.skipif(os.name != "nt", reason="Windows virtualenv redirector and Job")
def test_assignment_failure_before_ack_keeps_ownership_unverified(tmp_path, monkeypatch):
    run = subject()
    identity, ack = (tmp_path / name for name in ("identity.json", "ack.json"))
    code = """
import json, os, pathlib, sys, time
identity, ack = map(pathlib.Path, sys.argv[1:3])
identity.write_text(json.dumps({'actual_pid': os.getpid(),
    'parent_pid': int(sys.argv[3]), 'nonce': 'assign',
    'arm': 'control_entropy_001'}), encoding='utf-8')
while not ack.exists(): time.sleep(.02)
"""
    child = subprocess.Popen([sys.executable, "-u", "-c", code,
                              str(identity), str(ack), str(os.getpid())],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    class RejectJob:
        def __init__(self, _handle):
            raise RuntimeError("assignment refused")
    monkeypatch.setattr(run.base, "OwnedWindowsJob", RejectJob)
    try:
        with pytest.raises(run.OwnedExitUnverified) as exc:
            run.wait_owned_child(child, identity, ack, arm="control_entropy_001",
                                 nonce="assign", parent_pid=os.getpid(), timeout=10.)
        assert exc.value.actual_pid == run.base.legacy._read(identity)["actual_pid"]
        assert not ack.exists()
        assert child.poll() is not None
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=5.)
