"""Independent coordinator-exit ACK gate; no training or worker entry point.

The failed October 15 stage is immutable. A future fresh run may use this
gate only after its own worker, coordinator, and safety checks are complete.
"""

import hashlib
import json
import math
from pathlib import Path
import time

from experiments.critic_probe.runner import atomic_json


RUN = "ppo_paired_advantage_autoclose_repair_20261017"
MIN_RESERVE_SECONDS = 600
LOCK_NAMES = ("run.lock", "run.lock.claim", "formal.claim", "finalize.claim")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _locks_clear(stage, output):
    return (not (stage / "coordinator.claim").exists()
            and not any((output / name).exists() for name in LOCK_NAMES))


def _finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _verify_sources(root, stage, expected_manifest_sha256):
    manifest = stage / "source_gate.json"
    if (type(expected_manifest_sha256) is not str
            or len(expected_manifest_sha256) != 64
            or hashlib.sha256(manifest.read_bytes()).hexdigest() != expected_manifest_sha256):
        raise ValueError("Source manifest differs from independent seal")
    sources = _read(manifest)
    if not isinstance(sources, dict) or not sources:
        raise ValueError("Sealed source identities are missing")
    for name, expected in sources.items():
        path = Path(name).resolve()
        if (not path.is_relative_to(root) or not path.is_file()
                or type(expected) is not str
                or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
            raise ValueError("Sealed source identity differs")


def _retract(root, error, clock, observed_pid, observed_returncode,
             observed_worker_pid):
    """Never leave a comparison or final ACK bit after a failed root audit."""
    stage = root / "diagnostics" / RUN
    output = root / "results" / RUN
    summary_path = output / "summary.json"
    budget_path = stage / "budget.json"
    if summary_path.exists():
        summary = _read(summary_path)
        for name in ("aggregate", "comparisons", "predeclared_screen_passed"):
            summary.pop(name, None)
        summary.update(
            status="failed_no_comparison", complete=False,
            training_complete=False, safety_verified=False,
            owner_exit_verified=False, coordinator_exit_verified=False,
            error=f"{type(error).__name__}: {error}",
        )
        atomic_json(summary_path, summary)
    if not budget_path.exists():
        return
    budget = _read(budget_path)
    budget.update(status="failed", complete=False)
    if _finite_number(budget.get("elapsed_seconds")) is None:
        limit = _finite_number(budget.get("limit_seconds"))
        budget["elapsed_seconds"] = limit if limit is not None else 1e308
    atomic_json(budget_path, budget)
    terminal_path = stage / "coordinator_terminal.json"
    owner_path = stage / "owner_exit.json"
    identity_path = stage / "worker_identity.json"
    if (terminal_path.exists() and owner_path.exists()
            and identity_path.exists() and _locks_clear(stage, output)):
        terminal = _read(terminal_path)
        owner = _read(owner_path)
        identity = _read(identity_path)
        if not all(isinstance(item, dict) for item in (terminal, owner, identity)):
            return
        worker_proof = terminal.get("worker_proof")
        if not isinstance(worker_proof, dict):
            worker_proof = {}
        if (type(observed_pid) is int and observed_pid > 0
                and type(observed_returncode) is int
                and type(observed_worker_pid) is int and observed_worker_pid > 0
                and terminal.get("pid") == observed_pid
                and terminal.get("returncode") == observed_returncode
                and terminal.get("published") is True
                and owner.get("owner_pid") == observed_worker_pid
                and identity.get("actual_pid") == observed_worker_pid
                and worker_proof.get("owner_pid") == observed_worker_pid
                and budget.get("owner_pid") in (None, observed_worker_pid)
                and owner.get("owner_exited") is True
                and owner.get("descendants_exited") is True
                and type(owner.get("actual_returncode")) is int
                and type(owner.get("launcher_returncode")) is int
                and owner.get("descendant_cleanup_required") is False
                and owner.get("timed_out") is False):
            recorded = _finite_number(budget.get("elapsed_seconds"))
            epoch = _finite_number(budget.get("epoch"))
            now = _finite_number(clock())
            if recorded is None:
                recorded = 0
            if now is None or epoch is None:
                limit = _finite_number(budget.get("limit_seconds"))
                elapsed = limit if limit is not None else 1e308
            else:
                elapsed = max(recorded, now - epoch) + 5
            budget["elapsed_seconds"] = elapsed
            budget["session_start_utc"] = None
            budget["owner_pid"] = None
    atomic_json(budget_path, budget)


def ack_coordinator_exit(
        root, *, observed_session, observed_pid, observed_returncode,
        observed_worker_pid, expected_source_gate_sha256,
        expected_epoch, expected_deadline, reserve_seconds, clock=None):
    """Publish the final bit only with actual-exit proof and accounted tail."""
    root = Path(root).resolve()
    stage = root / "diagnostics" / RUN
    output = root / "results" / RUN
    clock = time.time if clock is None else clock
    try:
        terminal = _read(stage / "coordinator_terminal.json")
        owner = _read(stage / "owner_exit.json")
        budget = _read(stage / "budget.json")
        summary = _read(output / "summary.json")
        epoch = float(budget["epoch"])
        deadline = float(budget["deadline"])
        limit = float(budget["limit_seconds"])
        recorded = _finite_number(budget.get("elapsed_seconds"))
        sealed_epoch = _finite_number(expected_epoch)
        sealed_deadline = _finite_number(expected_deadline)
        worker_identity = _read(stage / "worker_identity.json")
        worker_proof = terminal.get("worker_proof")
        if not isinstance(worker_proof, dict):
            worker_proof = {}
        if (type(observed_session) is not int or observed_session <= 0
                or type(observed_pid) is not int or observed_pid <= 0
                or type(observed_returncode) is not int or observed_returncode != 0
                or type(observed_worker_pid) is not int or observed_worker_pid <= 0
                or owner.get("owner_pid") != observed_worker_pid
                or worker_identity.get("actual_pid") != observed_worker_pid
                or worker_proof.get("owner_pid") != observed_worker_pid
                or terminal.get("pid") != observed_pid
                or terminal.get("returncode") != 0
                or terminal.get("published") is not True
                or owner.get("owner_exited") is not True
                or owner.get("descendants_exited") is not True
                or owner.get("actual_returncode") != 0
                or owner.get("launcher_returncode") != 0
                or owner.get("descendant_cleanup_required") is not False
                or owner.get("timed_out") is not False
                or not _locks_clear(stage, output)
                or budget.get("status") != "complete"
                or budget.get("complete") is not True
                or budget.get("session_start_utc") is not None
                or not math.isfinite(epoch) or not math.isfinite(deadline)
                or not math.isfinite(limit) or limit <= 0
                or recorded is None or recorded < 0
                or sealed_epoch is None or sealed_deadline is None
                or abs(epoch - sealed_epoch) > 1e-6
                or abs(deadline - sealed_deadline) > 1e-6
                or abs(deadline - epoch - limit) > 1e-6
                or summary.get("status") != "complete"
                or summary.get("complete") is not True
                or summary.get("training_complete") is not True
                or summary.get("safety_verified") is not True
                or summary.get("owner_exit_verified") is not True
                or summary.get("coordinator_exit_verified") is not False
                or not isinstance(summary.get("aggregate"), dict)):
            raise ValueError("Closed worker and actual coordinator exit proof required")
        if (type(reserve_seconds) not in (int, float)
                or not math.isfinite(reserve_seconds)
                or reserve_seconds < MIN_RESERVE_SECONDS):
            raise ValueError("At least 600 seconds of root tail must be reserved")
        _verify_sources(root, stage, expected_source_gate_sha256)
        started = clock()
        if not math.isfinite(started):
            raise ValueError("Non-finite root clock")
        reserved_elapsed = max(recorded, started - epoch) + reserve_seconds
        if reserved_elapsed >= limit or started + reserve_seconds >= deadline:
            raise TimeoutError("Insufficient continuous budget for final ACK")

        budget["elapsed_seconds"] = reserved_elapsed
        atomic_json(stage / "budget.json", budget)

        def check_tail():
            now = clock()
            if not math.isfinite(now) or now - epoch > reserved_elapsed or now >= deadline:
                raise TimeoutError("Final acknowledgement overran reserved tail")

        check_tail()
        summary.update(
            coordinator_exit_verified=True,
            coordinator_observed_session=observed_session,
            elapsed_seconds=reserved_elapsed,
        )
        atomic_json(output / "summary.json", summary)
        check_tail()
        return True
    except BaseException as error:
        _retract(root, error, clock, observed_pid, observed_returncode,
                 observed_worker_pid)
        raise
