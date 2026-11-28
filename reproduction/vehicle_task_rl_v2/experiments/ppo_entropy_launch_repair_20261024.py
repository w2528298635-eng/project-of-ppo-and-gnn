"""Distinct one-use entropy stage with authenticated actual-Python Job ownership."""

import ctypes
from ctypes import wintypes
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments import ppo_entropy_ab_20261024 as base


RUN = "ppo_entropy_ab_launch_repair_20261024"
EPOCH = 1792831200
DEADLINE = 1792874400
NO_NEW_COMPUTE = 1792870800
ARMS = {
    "control_entropy_001": ("ppo_entropy_control_launch_repair_20261024", 0.01),
    "zero_entropy_000": ("ppo_entropy_zero_launch_repair_20261024", 0.0),
}
ORIGINAL_SOURCE_PATHS = base.source_paths
ORIGINAL_COORDINATE = base.coordinate


class OwnedExitUnverified(RuntimeError):
    """Ownership is unresolved; a closed budget would be an unsafe assertion."""

    def __init__(self, message: str, *, actual_pid=None, launcher_pid=None):
        super().__init__(message)
        self.actual_pid = actual_pid
        self.launcher_pid = launcher_pid


def source_paths(root: Path) -> tuple[Path, ...]:
    root = Path(root).resolve()
    own = (
        root / "experiments/ppo_entropy_launch_repair_20261024.py",
        root / "tests/day/test_ppo_entropy_launch_repair_20261024.py",
        root / "docs/superpowers/specs/2026-10-24-ppo-entropy-launch-repair-design.md",
        root / "docs/superpowers/plans/2026-10-24-ppo-entropy-launch-repair.md",
    )
    return tuple(sorted(set((*ORIGINAL_SOURCE_PATHS(root), *own))))


def verify_worker_identity(row: dict, *, arm: str, launcher_pid: int,
                           parent_pid: int, nonce: str) -> int:
    if (arm not in ARMS or type(launcher_pid) is not int or launcher_pid <= 0
            or type(parent_pid) is not int or parent_pid <= 0
            or not nonce or type(row) is not dict
            or type(row.get("actual_pid")) is not int
            or row["actual_pid"] <= 0
            or row["actual_pid"] in (launcher_pid, parent_pid)
            or row != {"actual_pid": row["actual_pid"], "parent_pid": parent_pid,
                       "nonce": nonce, "arm": arm}):
        raise ValueError("Nonce-bound actual Python differs from launcher/parent identity")
    return row["actual_pid"]


def verify_owner_exit(row: dict, *, expected_pid: int) -> bool:
    if (type(expected_pid) is not int or expected_pid <= 0
            or type(row) is not dict
            or type(row.get("launcher_pid")) is not int
            or row["launcher_pid"] <= 0 or row["launcher_pid"] == expected_pid
            or row != {"actual_pid": expected_pid, "actual_returncode": 0,
                       "launcher_pid": row["launcher_pid"], "launcher_returncode": 0,
                       "descendants_exited": True, "forced_cleanup": False}):
        raise ValueError("Actual and launcher exit0 with all descendants gone required")
    return True


def wait_owned_child(child, identity_path: Path, ack_path: Path, *, arm: str,
                     nonce: str, parent_pid: int, timeout: float) -> dict:
    """Open nonce-authenticated actual PID; bind Job before ACK; witness both exits."""
    if os.name != "nt" or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Finite Windows owner observation required")
    import _winapi
    identity_path, ack_path = Path(identity_path), Path(ack_path)
    started = time.monotonic()
    handle, job, actual = None, None, None
    try:
        while not identity_path.exists():
            if child.poll() is not None:
                raise RuntimeError("Launcher exited before actual Python identity")
            if time.monotonic() - started >= min(timeout, 120.):
                raise TimeoutError("Actual Python identity unavailable before ACK")
            time.sleep(.05)
        identity = base.legacy._read(identity_path)
        actual = verify_worker_identity(identity, arm=arm, launcher_pid=child.pid,
                                        parent_pid=parent_pid, nonce=nonce)
        handle = _winapi.OpenProcess(0x00101101, False, actual)
        job = base.OwnedWindowsJob(handle)
        base.legacy.atomic_json(ack_path, identity)
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("Owner window elapsed before actual exit")
        signaled = _winapi.WaitForSingleObject(handle, int(min(remaining * 1000, 0xFFFFFFFE)))
        if signaled != _winapi.WAIT_OBJECT_0:
            raise TimeoutError("Actual Python did not exit in original window")
        get_code = ctypes.WinDLL("kernel32", use_last_error=True).GetExitCodeProcess
        get_code.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        get_code.restype = wintypes.BOOL
        actual_code = wintypes.DWORD()
        if not get_code(handle, ctypes.byref(actual_code)) or actual_code.value == 259:
            raise RuntimeError("Actual Python exit code unavailable")
        launcher_code = child.wait(timeout=10.)
        until = time.monotonic() + 2.
        while job.active() and time.monotonic() < until:
            time.sleep(.05)
        if job.active():
            raise RuntimeError("Owned descendants remained after Python exit")
        result = {"actual_pid": actual, "actual_returncode": int(actual_code.value),
                  "launcher_pid": child.pid, "launcher_returncode": launcher_code,
                  "descendants_exited": True, "forced_cleanup": False}
        verify_owner_exit(result, expected_pid=actual)
        return result
    except BaseException as original:
        cleanup_error = None
        try:
            if job is not None and job.active():
                job.terminate()
            elif handle is not None and _winapi.WaitForSingleObject(handle, 0) != _winapi.WAIT_OBJECT_0:
                _winapi.TerminateProcess(handle, 1)
            if handle is not None and _winapi.WaitForSingleObject(handle, 10000) != _winapi.WAIT_OBJECT_0:
                raise RuntimeError("Actual Python exit remained unverified after termination")
            if job is not None:
                until = time.monotonic() + 10.
                while job.active() and time.monotonic() < until:
                    time.sleep(.05)
                if job.active():
                    raise RuntimeError("Owned descendants remained after termination")
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=10.)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10.)
            if child.poll() is None:
                raise RuntimeError("Launcher exit remained unverified")
        except BaseException as error:
            cleanup_error = error
        if cleanup_error is not None or job is None:
            detail = (f"{type(cleanup_error).__name__}: {cleanup_error}"
                      if cleanup_error is not None else "Job ownership was never verified")
            raise OwnedExitUnverified(
                f"{type(original).__name__}: {original}; cleanup: "
                f"{detail}",
                actual_pid=actual, launcher_pid=child.pid) from original
        raise
    finally:
        close_error = None
        try:
            if job is not None:
                job.close()
        except BaseException as error:
            close_error = error
        try:
            if handle is not None:
                _winapi.CloseHandle(handle)
        except BaseException as error:
            close_error = close_error or error
        if close_error is not None:
            raise OwnedExitUnverified(
                f"Owned handle closure failed: {type(close_error).__name__}: {close_error}",
                actual_pid=actual, launcher_pid=child.pid) from close_error


def own_child(root: Path, arm: str, *, nonce: str, timeout: float) -> dict:
    root = Path(root).resolve()
    stage, _ = base.stage_paths(root)
    identity = stage / f"worker_identity_{arm}.json"
    ack = stage / f"worker_ack_{arm}.json"
    if identity.exists() or ack.exists():
        raise FileExistsError("One actual Python worker per arm")
    with (stage / f"{arm}.stdout.log").open("x", encoding="utf-8") as out, (
            stage / f"{arm}.stderr.log").open("x", encoding="utf-8") as err:
        child = subprocess.Popen(
            [sys.executable, "-u", "-m", "experiments.ppo_entropy_launch_repair_20261024",
             "worker", "--root", str(root), "--arm", arm, "--nonce", nonce],
            cwd=root, stdout=out, stderr=err)
    return wait_owned_child(child, identity, ack, arm=arm, nonce=nonce,
                            parent_pid=os.getpid(), timeout=timeout)


def coordinate(root: Path) -> int:
    """Retain conservative ownership if the inherited coordinator closes on error."""
    try:
        return ORIGINAL_COORDINATE(root)
    except OwnedExitUnverified as error:
        stage = Path(root).resolve() / "diagnostics" / RUN
        budget = base.legacy._read(stage / "budget.json")
        identity = base.legacy._read(stage / "coordinator_identity.json")
        owner = error.actual_pid or error.launcher_pid
        budget.update(status="failed_unverified_owned_exit", complete=False,
                      owner_pid=owner, session_start_utc=identity["started_utc"],
                      elapsed_seconds=max(float(budget["elapsed_seconds"]),
                                          time.time() - EPOCH) + 5.)
        base.legacy.atomic_json(stage / "budget.json", budget)
        base.legacy.atomic_json(stage / "unresolved_owned_exit.claim", {
            "actual_pid": error.actual_pid, "launcher_pid": error.launcher_pid,
            "coordinator_pid": identity["pid"], "error": str(error)})
        raise


def configure():
    """Bind only this process; leave the failed predecessor's files untouched."""
    names = ("RUN", "EPOCH", "DEADLINE", "NO_NEW_COMPUTE", "ARMS",
             "source_paths", "verify_worker_identity", "verify_owner_exit", "own_child",
             "coordinate")
    saved = {name: getattr(base, name) for name in names}
    updates = {"RUN": RUN, "EPOCH": EPOCH, "DEADLINE": DEADLINE,
               "NO_NEW_COMPUTE": NO_NEW_COMPUTE, "ARMS": ARMS,
               "source_paths": source_paths,
               "verify_worker_identity": verify_worker_identity,
               "verify_owner_exit": verify_owner_exit, "own_child": own_child,
               "coordinate": coordinate}
    for name, value in updates.items():
        setattr(base, name, value)

    def restore():
        for name, value in saved.items():
            setattr(base, name, value)

    return restore


def main(argv=None) -> int:
    restore = configure()
    try:
        return base.main(argv)
    finally:
        restore()


if __name__ == "__main__":
    raise SystemExit(main())
