"""Owned, self-closing five-hour paired PPO A/B supervisor."""

import argparse
import json
import math
import os
import re
import secrets
from contextlib import contextmanager
from pathlib import Path
import sys
import time

from experiments import ppo_paired_advantage_20261013 as gate
from experiments import ppo_paired_advantage_run_20261013 as prior
from experiments import ppo_paired_advantage_retest_20261014 as retest
from experiments.critic_probe.runner import atomic_json
from experiments.critic_probe.trajectory import sha
from experiments.owned_windows_process_20261012 import execute_owned

RUN = "ppo_paired_advantage_autoclose_20261015"
EPOCH = 1792005925
DEADLINE = EPOCH + 18000
NO_NEW_COMPUTE = DEADLINE - 1200


def validate_owned_exit(proof, *, expected_pid):
    if (type(expected_pid) is not int or expected_pid <= 0
            or proof.get("owner_pid") != expected_pid
            or proof.get("owner_exited") is not True
            or proof.get("actual_returncode") != 0
            or proof.get("launcher_returncode") != 0
            or proof.get("returncode") != 0
            or proof.get("descendants_exited") is not True
            or proof.get("descendant_cleanup_required") is not False
            or proof.get("timed_out") is not False):
        raise ValueError("Matching actual and launcher exit0 without forced cleanup required")
    return expected_pid


def can_start_formal(now):
    if not math.isfinite(now) or now < EPOCH or DEADLINE - now < 7200:
        raise TimeoutError("Five-hour authorization cannot fit formal A/B and closure")
    return True


def verify_unchanged_core(proof):
    if not proof or any(not Path(name).is_file() or sha(name) != expected
                        for name, expected in proof.items()):
        raise ValueError("Historical full-suite core source identity differs")
    return True


@contextmanager
def fresh_scope():
    values = dict(RUN=RUN, EPOCH=EPOCH, DEADLINE=DEADLINE,
                  NO_NEW_COMPUTE=NO_NEW_COMPUTE)
    modules = (gate, prior, retest)
    previous = [(module, {name: getattr(module, name) for name in values})
                for module in modules]
    try:
        for module in modules:
            for name, value in values.items():
                setattr(module, name, value)
        yield
    finally:
        for module, old in previous:
            for name, value in old.items():
                setattr(module, name, value)


@contextmanager
def _prepare_scope():
    """Only retarget the output; inherited TRAIN gate must retain its old RUN."""
    values = dict(RUN=RUN, EPOCH=EPOCH, DEADLINE=DEADLINE,
                  NO_NEW_COMPUTE=NO_NEW_COMPUTE)
    previous = {name: getattr(retest, name) for name in values}
    try:
        for name, value in values.items():
            setattr(retest, name, value)
        yield
    finally:
        for name, value in previous.items():
            setattr(retest, name, value)


def finalize_owned(root, proof, *, observed_session):
    """Publish only after the authenticated actual child and all descendants exit."""
    root = Path(root).resolve()
    output = root / "results" / RUN
    stage = root / "diagnostics" / RUN
    owner = prior._read(stage / "worker_identity.json")["actual_pid"]
    try:
        validate_owned_exit(proof, expected_pid=owner)
    except BaseException as error:
        if proof.get("owner_exited") is True and proof.get("descendants_exited") is True:
            with fresh_scope():
                prior._fail_closed(output, stage, error)
            budget = prior._read(stage / "budget.json")
            budget["limit_seconds"] = 18000
            atomic_json(stage / "budget.json", budget)
        raise
    atomic_json(stage / "owner_exit.json", {**proof, "observed_session": observed_session})
    with fresh_scope():
        try:
            result = prior.finalize(root, observed_session=observed_session,
                                    observed_pid=owner, observed_returncode=0)
            budget = prior._read(stage / "budget.json")
            elapsed = max(float(budget["elapsed_seconds"]), time.time() - EPOCH) + 5
            if elapsed >= 18000 or time.time() + 5 >= DEADLINE:
                raise TimeoutError("Five-hour publication exceeded continuous window")
            budget.update(limit_seconds=18000, formal_worker_sessions=1,
                          elapsed_seconds=elapsed)
            atomic_json(stage / "budget.json", budget)
            summary = prior._read(output / "summary.json")
            summary.update(elapsed_seconds=elapsed, coordinator_exit_verified=False)
            atomic_json(output / "summary.json", summary)
            if time.time() - EPOCH + 5 > elapsed or time.time() >= DEADLINE:
                raise TimeoutError("Publication overran accounted tail")
            return result
        except BaseException as error:
            prior._fail_closed(output, stage, error)
            budget = prior._read(stage / "budget.json")
            budget["limit_seconds"] = 18000
            atomic_json(stage / "budget.json", budget)
            raise


def prepare_stage(root):
    """Reuse the sealed TRAIN gate and historical suite, without widening its claim."""
    root = Path(root).resolve()
    previous = root / "diagnostics/ppo_paired_advantage_retest_20261014"
    previous_summary = prior._read(root / "results/ppo_paired_advantage_retest_20261014/summary.json")
    core_source_path = previous / "source_gate.json"
    core = prior._read(core_source_path)
    verify_unchanged_core(core)
    log = previous / "full_final.log"
    lines = log.read_text(encoding="utf-8", errors="replace")
    session = previous_summary.get("full_suite_observed_session")
    pid = previous_summary.get("full_suite_actual_pid")
    if (previous_summary.get("status") != "failed_no_comparison"
            or previous_summary.get("complete") is not False
            or previous_summary.get("formal_worker_sessions") != 0
            or type(session) is not int or session <= 0
            or type(pid) is not int or pid <= 0
            or previous_summary.get("full_suite_actual_returncode") != 0
            or f"ACTUAL_PID={pid}\n" not in lines.replace("\r\n", "\n")
            or "COMMAND=python -m pytest -q\n" not in lines.replace("\r\n", "\n")
            or not re.search(r"(?m)^949 passed, 3 skipped, 14 warnings in 2688\.77s", lines)
            or " failed" in lines or " error" in lines):
        raise ValueError("Historical full-suite actual exit or log identity differs")
    with _prepare_scope():
        retest.prepare(root)
    stage = root / "diagnostics" / RUN
    historical = stage / "historical_core_gate.json"
    atomic_json(historical, {
        "historical_exit0": True, "session": session, "actual_pid": pid,
        "actual_returncode": 0, "log_sha256": sha(log),
        "historical_source_gate_sha256": sha(core_source_path),
        "new_coordinator_covered_by_full_suite": False,
    })
    source_gate = stage / "source_gate.json"
    sources = prior._read(source_gate)
    own = Path(__file__).resolve()
    test = own.parents[1] / "tests/day/test_ppo_paired_advantage_autoclose_20261015.py"
    owned = own.with_name("owned_windows_process_20261012.py")
    for path in (own, test, historical, owned):
        sources[str(path)] = sha(path)
    atomic_json(source_gate, sources)
    return historical


def verify_prepared(root):
    root = Path(root).resolve()
    stage = root / "diagnostics" / RUN
    source_gate = prior._read(stage / "source_gate.json")
    verify_unchanged_core(source_gate)
    historical = prior._read(stage / "historical_core_gate.json")
    previous = root / "diagnostics/ppo_paired_advantage_retest_20261014"
    if (historical.get("historical_exit0") is not True
            or historical.get("actual_returncode") != 0
            or historical.get("new_coordinator_covered_by_full_suite") is not False
            or historical.get("log_sha256") != sha(previous / "full_final.log")
            or historical.get("historical_source_gate_sha256") != sha(previous / "source_gate.json")):
        raise ValueError("Historical full-suite provenance changed")
    verify_unchanged_core(prior._read(previous / "source_gate.json"))
    targeted = prior._read(stage / "targeted_gate.json")
    own = Path(__file__).resolve()
    test = own.parents[1] / "tests/day/test_ppo_paired_advantage_autoclose_20261015.py"
    if (targeted.get("actual_exit0") is not True
            or type(targeted.get("tests_passed")) is not int
            or targeted["tests_passed"] < 8
            or targeted.get("module_sha256") != sha(own)
            or targeted.get("test_sha256") != sha(test)):
        raise ValueError("Current focused supervisor test gate missing or stale")
    return True


def run_worker(root):
    root = Path(root).resolve()
    verify_prepared(root)
    can_start_formal(time.time())
    stage = root / "diagnostics" / RUN
    output = root / "results" / RUN
    budget = prior._read(stage / "budget.json")
    if budget.get("formal_worker_sessions") != 1:
        raise ValueError("Only the unique owned formal attempt may run")
    with fresh_scope():
        try:
            return prior.worker(root)
        finally:
            budget = prior._read(stage / "budget.json")
            budget.update(limit_seconds=18000, formal_worker_sessions=1,
                          elapsed_seconds=max(float(budget.get("elapsed_seconds", 0)),
                                              time.time() - EPOCH) + 5)
            atomic_json(stage / "budget.json", budget)


def _worker_handshake(root, *, token, supervisor_pid):
    stage = Path(root).resolve() / "diagnostics" / RUN
    claim = prior._read(stage / "coordinator.claim")
    if (claim.get("pid") != supervisor_pid or claim.get("token") != token
            or supervisor_pid == os.getpid()):
        raise ValueError("Worker is not owned by the unique coordinator")
    actual_pid = os.getpid()
    atomic_json(stage / "worker_start_identity.json", {
        "pid": actual_pid, "launcher_pid": os.getppid(),
        "supervisor_pid": supervisor_pid, "token": token,
    })
    ack = stage / "worker_start_ack.json"
    deadline = time.monotonic() + 30
    while not ack.exists() and time.monotonic() < deadline:
        time.sleep(.05)
    if not ack.exists() or prior._read(ack) != {"token": token, "pid": actual_pid}:
        raise RuntimeError("Actual Python handle and nonce ACK not verified")
    return run_worker(root)


def coordinate(root):
    """Attempt once; the owning process itself waits and closes the ledger."""
    root = Path(root).resolve()
    verify_prepared(root)
    can_start_formal(time.time())
    stage = root / "diagnostics" / RUN
    output = root / "results" / RUN
    budget = prior._read(stage / "budget.json")
    summary = prior._read(output / "summary.json")
    if (budget.get("status") != "gate_passed"
            or budget.get("formal_worker_sessions") != 0
            or budget.get("session_start_utc") is not None
            or summary.get("status") != "gate_passed"
            or summary.get("training_started") is not False
            or summary.get("complete") is not False
            or (output / "protocol.json").exists()):
        raise FileExistsError("Formal stage was already attempted or changed")
    claim_path = stage / "coordinator.claim"
    token = secrets.token_hex(16)
    fd = os.open(claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "token": token}, stream)
    proof = None
    error = None
    try:
        budget.update(formal_worker_sessions=1, status="owned_worker_launching",
                      elapsed_seconds=max(float(budget.get("elapsed_seconds", 0)),
                                          time.time() - EPOCH))
        atomic_json(stage / "budget.json", budget)
        command = [str(root / ".venv/Scripts/python.exe"), "-B", "-u", "-m",
                   "experiments.ppo_paired_advantage_autoclose_20261015", "worker",
                   "--root", str(root), "--token", token,
                   "--supervisor-pid", str(os.getpid())]
        with (stage / "formal_stdout.log").open("x", encoding="utf-8") as out, \
                (stage / "formal_stderr.log").open("x", encoding="utf-8") as err:
            proof = execute_owned(root, command, out=out, err=err,
                                  identity=stage / "worker_start_identity.json",
                                  ack=stage / "worker_start_ack.json", token=token,
                                  timeout=max(.1, DEADLINE - time.time() - 650),
                                  cleanup_path=stage / "owned_cleanup.json")
        print(json.dumps({"event": "owned_worker_exit", **proof}), flush=True)
        result = finalize_owned(root, proof, observed_session=os.getpid())
        atomic_json(stage / "coordinator_terminal.json", {
            "pid": os.getpid(), "returncode": 0, "worker_proof": proof,
            "published": result.get("complete") is True,
        })
    except BaseException as caught:
        error = caught
        safe_exit = (proof is not None and proof.get("owner_exited") is True
                     and proof.get("descendants_exited") is True)
        cleanup = stage / "owned_cleanup.json"
        if not safe_exit and cleanup.exists():
            row = prior._read(cleanup)
            safe_exit = row.get("launcher_exited") is True and row.get("descendants_exited") is True
        if safe_exit:
            with fresh_scope():
                prior._fail_closed(output, stage, caught)
            closed = prior._read(stage / "budget.json")
            closed.update(limit_seconds=18000, formal_worker_sessions=1)
            atomic_json(stage / "budget.json", closed)
        atomic_json(stage / "coordinator_terminal.json", {
            "pid": os.getpid(), "returncode": 1, "worker_proof": proof,
            "owned_exit_verified": safe_exit, "error": f"{type(caught).__name__}: {caught}",
        })
    finally:
        if claim_path.exists() and prior._read(claim_path) == {"pid": os.getpid(), "token": token}:
            claim_path.unlink()
        else:
            raise ValueError("Coordinator claim identity changed")
    if error is not None:
        raise error
    return 0


def _ack_coordinator_exit_verified(root, *, observed_session, observed_pid, observed_returncode):
    """Root-only final bit, after the persistent coordinator actually exits."""
    root = Path(root).resolve()
    stage = root / "diagnostics" / RUN
    output = root / "results" / RUN
    terminal = prior._read(stage / "coordinator_terminal.json")
    owner = prior._read(stage / "owner_exit.json")
    budget = prior._read(stage / "budget.json")
    summary = prior._read(output / "summary.json")
    if (type(observed_session) is not int or observed_session <= 0
            or type(observed_pid) is not int or observed_pid <= 0
            or observed_pid != terminal.get("pid")
            or observed_returncode != 0 or terminal.get("returncode") != 0
            or terminal.get("published") is not True
            or owner.get("owner_exited") is not True
            or owner.get("descendants_exited") is not True
            or owner.get("actual_returncode") != 0
            or owner.get("launcher_returncode") != 0
            or (stage / "coordinator.claim").exists()
            or any((output / name).exists() for name in
                   ("run.lock", "run.lock.claim", "formal.claim", "finalize.claim"))
            or budget.get("complete") is not True
            or budget.get("session_start_utc") is not None
            or budget.get("limit_seconds") != 18000
            or summary.get("complete") is not True
            or summary.get("training_complete") is not True
            or summary.get("safety_verified") is not True
            or summary.get("owner_exit_verified") is not True
            or summary.get("coordinator_exit_verified") is not False
            or not isinstance(summary.get("aggregate"), dict)):
        raise ValueError("Actual coordinator exit and closed safe worker required")
    verify_prepared(root)
    elapsed = max(float(budget["elapsed_seconds"]), time.time() - EPOCH) + 5
    if elapsed >= 18000 or time.time() + 5 >= DEADLINE:
        with fresh_scope():
            prior._fail_closed(output, stage, TimeoutError("Five-hour closure expired"))
        raise TimeoutError("Five-hour closure expired")
    budget["elapsed_seconds"] = elapsed
    atomic_json(stage / "budget.json", budget)
    summary.update(coordinator_exit_verified=True, coordinator_observed_session=observed_session,
                   elapsed_seconds=elapsed)
    atomic_json(output / "summary.json", summary)
    if time.time() - EPOCH + 5 > elapsed or time.time() >= DEADLINE:
        with fresh_scope():
            prior._fail_closed(output, stage, TimeoutError("Final acknowledgement overran"))
        raise TimeoutError("Final acknowledgement overran")
    return True


def ack_coordinator_exit(root, *, observed_session, observed_pid, observed_returncode):
    """A failed actual-exit audit must retract any premature comparison."""
    root = Path(root).resolve()
    stage = root / "diagnostics" / RUN
    output = root / "results" / RUN
    try:
        return _ack_coordinator_exit_verified(
            root, observed_session=observed_session, observed_pid=observed_pid,
            observed_returncode=observed_returncode)
    except BaseException as error:
        budget_path = stage / "budget.json"
        summary_path = output / "summary.json"
        owner_path = stage / "owner_exit.json"
        if budget_path.exists() and summary_path.exists() and owner_path.exists():
            budget = prior._read(budget_path)
            summary = prior._read(summary_path)
            owner = prior._read(owner_path)
            if (summary.get("complete") is True
                    and budget.get("session_start_utc") is None
                    and owner.get("owner_exited") is True
                    and owner.get("descendants_exited") is True):
                with fresh_scope():
                    prior._fail_closed(output, stage, error)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "coordinate", "worker", "ack"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--token")
    parser.add_argument("--supervisor-pid", type=int)
    parser.add_argument("--session", type=int)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--returncode", type=int)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare_stage(args.root)
    elif args.mode == "worker":
        raise SystemExit(_worker_handshake(args.root, token=args.token,
                                           supervisor_pid=args.supervisor_pid))
    elif args.mode == "ack":
        ack_coordinator_exit(args.root, observed_session=args.session,
                             observed_pid=args.pid, observed_returncode=args.returncode)
    else:
        raise SystemExit(coordinate(args.root))
