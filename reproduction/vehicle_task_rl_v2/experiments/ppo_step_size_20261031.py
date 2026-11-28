"""One bounded, resume-aware owner for the frozen K5 learning-rate PPO pair.

The coordinator and root finalizer are separate: the worker cannot publish a
positive comparison while its own process or the coordinator still exists.
"""

import argparse
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import secrets
import sys
import time
import uuid

import torch

from experiments import ppo_entropy_durable_journal_20261027 as journal
from experiments import ppo_step_size_worker_20261031 as worker
from experiments import ppo_fullpool_longrun_20261024 as legacy
from experiments import ppo_fullpool_longrun_core_20261023 as core
from experiments.critic_probe.runner import atomic_json
from experiments.critic_probe.trajectory import sha
from experiments.owned_windows_process_20261012 import execute_owned
from experiments.tiny_overfit_probe_20261006 import file_hashes


RUN = worker.RUN
ARMS = tuple(worker.ARM_LR)
LIMIT = 43200
TAIL = 3600
EPOCH = 1793431112
DEADLINE = 1793474312
NO_NEW_COMPUTE = 1793470712


def stage_paths(root: Path) -> tuple[Path, Path, Path]:
    root = Path(root).resolve()
    return (root / "diagnostics" / RUN, root / "results" / RUN,
            root / "checkpoints" / RUN)


def validate_window(*, epoch: int, deadline: int, no_new_compute: int,
                    now: float) -> bool:
    if (type(epoch) is not int or type(deadline) is not int
            or type(no_new_compute) is not int or not math.isfinite(now)
            or deadline - epoch != LIMIT
            or no_new_compute != deadline - TAIL):
        raise ValueError("Exactly one fixed twelve-hour window and one-hour tail required")
    if not epoch <= now < no_new_compute:
        raise TimeoutError("Original fixed computation window expired")
    return True


def publication_gate(evidence: dict, *, observed_session: int,
                     observed_pid: int, observed_returncode: int) -> bool:
    if (type(evidence) is not dict
            or type(observed_session) is not int or observed_session <= 0
            or type(observed_pid) is not int or observed_pid <= 0
            or observed_returncode != 0
            or evidence.get("session_id") != observed_session
            or evidence.get("coordinator_pid") != observed_pid
            or evidence.get("returncode") != 0):
        raise ValueError("Root-observed final coordinator exit0 required")
    if (not 0 <= evidence.get("budget_elapsed", float("inf")) < LIMIT
            or evidence.get("now", float("inf")) >= evidence.get("deadline", 0)
            or any(evidence.get(key) is not True for key in (
                "source_unchanged", "inputs_unchanged", "parent_unchanged",
                "protected_unchanged", "prior_unchanged", "claims_clear"))):
        raise ValueError("Original budget or immutable safety evidence differs")
    arms = evidence.get("arms")
    if (type(arms) is not dict or set(arms) != set(ARMS)
            or any(type(row) is not dict or row.get("updates") != 100
                   or row.get("candidates") != 6
                   or row.get("owner_exit0") is not True
                   or row.get("launcher_exit0") is not True
                   or row.get("descendants_exited") is not True
                   or row.get("forced_cleanup") is not False
                   or row.get("finite66") is not True
                   or row.get("complete720") is not True
                   or row.get("test_read") is not False
                   for row in arms.values())):
        raise ValueError("Both complete and safe frozen learning-rate arms required")
    return True


def _read(path: Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if type(value) is not dict:
        raise ValueError("Sealed JSON object required")
    return value


def read_complete(output: Path, *, deadline: int) -> dict:
    """Treat only a fully written, in-window marker as affirmative."""
    marker_path = Path(output) / "complete.json"
    if not marker_path.exists():
        raise ValueError("Final commit marker is absent")
    marker = _read(marker_path)
    published_utc = max(marker_path.stat().st_mtime,
                        Path(output).stat().st_mtime)
    if (type(deadline) is not int or marker.get("deadline") != deadline
            or published_utc >= deadline):
        raise ValueError("Final marker exceeded the original deadline")
    stage_budget = Path(output).parent.parent / "diagnostics" / RUN / "budget.json"
    if (marker.get("complete") is not True
            or type(marker.get("epoch")) is not int
            or type(marker.get("budget_elapsed")) not in (int, float)
            or not marker["epoch"] <= published_utc
            or not published_utc - marker["epoch"] < marker["budget_elapsed"] < LIMIT
            or marker.get("summary_sha256") != sha(Path(output) / "summary.json")
            or marker.get("aggregate_sha256") != sha(Path(output) / "aggregate_pending.json")
            or marker.get("budget_sha256") != sha(stage_budget)):
        raise ValueError("Final marker, reserved budget or pending evidence differs")
    return marker


def _write_final_marker(path: Path, marker: dict) -> None:
    """Durably stage bytes, then atomically rename as the sole positive act."""
    data = json.dumps(marker, sort_keys=True, allow_nan=False).encode("utf-8")
    temporary = Path(path).with_name(f".complete-{uuid.uuid4().hex}.tmp")
    with temporary.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    if time.time() >= marker["deadline"]:
        raise TimeoutError("Original deadline reached before marker rename")
    os.replace(temporary, path)


def source_paths(root: Path) -> tuple[Path, ...]:
    root = Path(root).resolve()
    own = (
        root / "experiments/ppo_entropy_durable_journal_20261027.py",
        root / "experiments/ppo_step_size_adapter_20261031.py",
        root / "experiments/ppo_step_size_worker_20261031.py",
        root / "experiments/ppo_step_size_20261031.py",
        root / "tests/day/test_ppo_step_size_adapter_20261031.py",
        root / "tests/day/test_ppo_step_size_worker_20261031.py",
        root / "tests/day/test_ppo_step_size_20261031.py",
        root / "tests/day/test_ppo_step_size_regression_20261031.py",
        root / "docs/superpowers/specs/2026-10-31-ppo-step-size-design.md",
        root / "docs/superpowers/plans/2026-10-31-ppo-step-size.md",
        root / "experiments/owned_windows_process_20261012.py",
    )
    return tuple(sorted(set((*legacy.source_paths(root), *own))))


def prior_paths(root: Path) -> tuple[Path, ...]:
    root = Path(root).resolve()
    stage, output, checkpoints = stage_paths(root)
    own = set(source_paths(root))
    paths = []
    for name in ("results", "checkpoints", "experiments", "tests", "snapshots"):
        folder = root / name
        if folder.exists():
            paths.extend(path for path in folder.rglob("*") if path.is_file()
                         and not path.is_relative_to(folder / RUN)
                         and not legacy._is_test_bytes(path)
                         and (name in ("results", "checkpoints", "snapshots")
                              or path.suffix == ".py") and path not in own)
    diagnostics = root / "diagnostics"
    if diagnostics.exists():
        paths.extend(path for path in diagnostics.iterdir() if path.is_file()
                     and not legacy._is_test_bytes(path)
                     and path.suffix.lower() in (".json", ".md", ".py",
                                                 ".yaml", ".yml"))
        for folder in diagnostics.iterdir():
            if folder.is_dir() and folder.name != RUN:
                paths.extend(path for path in folder.iterdir() if path.is_file()
                             and not legacy._is_test_bytes(path)
                             and path.suffix.lower() in (".json", ".md", ".py",
                                                         ".yaml", ".yml"))
                snapshots = folder / "snapshots"
                if snapshots.exists():
                    paths.extend(path for path in snapshots.rglob("*") if path.is_file()
                                 and not legacy._is_test_bytes(path)
                                 and path.suffix.lower() in (".json", ".md", ".py",
                                                             ".yaml", ".yml"))
    return tuple(sorted(set(paths)))


def capture_baseline(root: Path) -> dict:
    root = Path(root).resolve()
    return {"source": legacy._hashes(source_paths(root)),
            "protected": legacy.capture_protected_nontest(root),
            "prior": file_hashes(prior_paths(root))}


def verify_ack(identity: dict, request: dict, ack: dict) -> bool:
    if (type(identity) is not dict or type(request) is not dict
            or any(type(identity.get(key)) is not int or identity[key] <= 0
                   for key in ("pid", "launcher_pid", "supervisor_pid"))
            or len({identity["pid"], identity["launcher_pid"],
                    identity["supervisor_pid"]}) != 3
            or identity.get("supervisor_pid") != request.get("supervisor_pid")
            or identity.get("token") != request.get("token")):
        raise ValueError("Owned worker identity differs")
    if ack != {"pid": identity["pid"], "token": identity["token"]}:
        raise ValueError("Authenticated Job ACK differs")
    return True


def authorized_budget(budget: dict, *, now: float) -> dict:
    """Adopt the already-running physical window, never create a fresh one."""
    if (type(budget) is not dict or budget.get("stage") != RUN
            or budget.get("epoch") != EPOCH or budget.get("deadline") != DEADLINE
            or budget.get("no_new_compute") != NO_NEW_COMPUTE
            or budget.get("total_seconds") != LIMIT
            or budget.get("sessions") != 0 or budget.get("owner") is not None
            or budget.get("status") != "planning"):
        raise ValueError("Original approved stage budget is required")
    validate_window(epoch=EPOCH, deadline=DEADLINE,
                    no_new_compute=NO_NEW_COMPUTE, now=now)
    return budget


def _validate_closed_budget(budget: dict) -> bool:
    if (type(budget) is not dict
            or budget.get("status") != "pending_coordinator_exit"
            or budget.get("sessions") != 1
            or budget.get("owner_pid") is not None
            or budget.get("session_start_utc") is not None):
        raise ValueError("Exactly one coordinator session must close ownership")
    return True


def _require_fresh_coordinator_budget(budget: dict) -> bool:
    if (type(budget) is not dict or budget.get("status") != "preflight"
            or budget.get("sessions") != 0
            or budget.get("owner_pid") is not None
            or budget.get("session_start_utc") is not None):
        raise ValueError("Only one fresh coordinator session is permitted")
    return True


def _validate_closure_reserve(seconds: float) -> float:
    if (type(seconds) not in (int, float) or not math.isfinite(seconds)
            or seconds < 1200.):
        raise ValueError("At least 1200 seconds of final closure reserve required")
    return float(seconds)


def _owned_timeout(config: dict, *, now: float) -> float:
    remaining = min(config["no_new_compute"] - now,
                    config["deadline"] - now - 1200.)
    if not math.isfinite(remaining) or remaining <= 0:
        raise TimeoutError("No safe owned-worker window remains")
    return remaining


def preflight(root: Path) -> dict:
    """Freeze the only wall-clock window and immutable input/protection baseline."""
    root = Path(root).resolve()
    epoch, deadline, no_new_compute = EPOCH, DEADLINE, NO_NEW_COMPUTE
    validate_window(epoch=epoch, deadline=deadline,
                    no_new_compute=no_new_compute, now=time.time())
    stage, output, checkpoints = stage_paths(root)
    if (output.exists() or checkpoints.exists()
            or any((stage / name).exists() for name in (
                "config.json", "preflight_complete.json", "baseline_before.json"))):
        raise FileExistsError("New learning-rate outputs already exist; do not reset")
    authorized_budget(_read(stage / "budget.json"), now=time.time())
    if not torch.cuda.is_available():
        raise RuntimeError("Original frozen PPO requires existing CUDA")
    config = {"run": RUN, "epoch": epoch, "deadline": deadline,
              "no_new_compute": no_new_compute, "limit_seconds": LIMIT,
              "seed": worker.SEED, "arms": worker.ARM_LR,
              "updates": 100, "episodes_per_update": 16,
              "parent_sha256": legacy.PARENT_SHA,
              "test_days_read": False, "ect_action_filter": False,
              "search": False}
    atomic_json(stage / "config.json", config)
    atomic_json(stage / "budget.json", {
        "run": RUN, "epoch": epoch, "deadline": deadline,
        "no_new_compute": no_new_compute, "limit_seconds": LIMIT,
        "elapsed_seconds": max(0., time.time() - epoch), "sessions": 0, "session_start_utc": None,
        "owner_pid": None, "status": "preflight", "complete": False})
    baseline = capture_baseline(root)
    atomic_json(stage / "baseline_before.json", baseline)
    prepared = legacy.prepare_inputs(root, "cuda")
    if (len(prepared["training"]) != 300 or len(prepared["selection"]) != 15
            or len(prepared["gate"]) != 30 or len(prepared["input_hashes"]) != 352
            or capture_baseline(root) != baseline):
        raise ValueError("Frozen TRAIN/VAL, source or protection differed in preflight")
    atomic_json(stage / "input_before.json", prepared["input_hashes"])
    atomic_json(stage / "preflight_complete.json", {
        "config_sha256": sha(stage / "config.json"),
        "baseline_sha256": sha(stage / "baseline_before.json"),
        "input_sha256": sha(stage / "input_before.json"),
        "parent_finite66": True, "test_days_read": False})
    return config


def _config(root: Path, *, allow_tail: bool = False) -> dict:
    stage, _, _ = stage_paths(root)
    config = _read(stage / "config.json")
    now = time.time()
    validate_window(epoch=config["epoch"], deadline=config["deadline"],
                    no_new_compute=config["no_new_compute"],
                    now=min(now, config["no_new_compute"] - 1)
                    if allow_tail else now)
    if allow_tail and now >= config["deadline"]:
        raise TimeoutError("Original fixed publication window expired")
    seal = _read(stage / "preflight_complete.json")
    if (config.get("run") != RUN or config.get("seed") != worker.SEED
            or config.get("arms") != worker.ARM_LR
            or config.get("parent_sha256") != legacy.PARENT_SHA
            or sha(stage / "config.json") != seal["config_sha256"]
            or sha(stage / "baseline_before.json") != seal["baseline_sha256"]
            or sha(stage / "input_before.json") != seal["input_sha256"]):
        raise ValueError("Frozen learning-rate protocol differs")
    return config


def worker_main(root: Path, *, arm: str, session: str) -> int:
    """Block before any CUDA work until this actual Python is Job-bound."""
    root = Path(root).resolve()
    if arm not in ARMS or not session.startswith(f"{arm}-"):
        raise ValueError("Only the two frozen learning-rate worker arms are allowed")
    stage, output, checkpoints = stage_paths(root)
    request_path = stage / "sessions" / session / "request.json"
    request = _read(request_path)
    identity = {"pid": os.getpid(), "launcher_pid": os.getppid(),
                "supervisor_pid": request["supervisor_pid"],
                "token": request["token"]}
    identity["process_created_utc"] = _process_start_utc(identity["pid"])
    identity["launcher_created_utc"] = _process_start_utc(
        identity["launcher_pid"])
    atomic_json(request_path.parent / "identity.json", identity)
    ack_path = request_path.parent / "ack.json"
    until = time.monotonic() + 120.
    while not ack_path.exists():
        if time.monotonic() >= until:
            raise TimeoutError("No nonce-bound actual Python Job ACK")
        time.sleep(.05)
    verify_ack(identity, request, _read(ack_path))
    config = _config(root)
    if _read(stage / "coordinator.claim").get("pid") != request["supervisor_pid"]:
        raise ValueError("Coordinator ownership changed before CUDA work")
    torch.set_num_threads(2)
    stop = lambda: time.time() >= config["no_new_compute"]
    if stop():
        raise TimeoutError("No-new-compute cutoff reached before worker")
    baseline = _read(stage / "baseline_before.json")
    input_hashes = _read(stage / "input_before.json")
    if capture_baseline(root) != baseline or legacy._hashes(
            map(Path, input_hashes)) != input_hashes:
        raise ValueError("Frozen source, parent or input changed before worker")
    prepared = legacy.prepare_inputs(root, "cuda")
    if prepared["input_hashes"] != input_hashes:
        raise ValueError("Prepared TRAIN/VAL inputs changed")
    plan = core.schedule(worker.SEED)
    training, selection, gate = (prepared[name] for name in (
        "training", "selection", "gate"))
    train30 = tuple(training[scale * 100 + index]
                    for scale in range(3) for index in range(10))
    folder = checkpoints / arm
    choice = worker.run_training_arm(
        folder, arm=arm, parent=prepared["parent"], schema=prepared["schema"],
        training=training, selection=selection, plan=plan, should_stop=stop)
    screen = worker.finish_arm(
        folder, arm=arm, parent=prepared["parent"], schema=prepared["schema"],
        train30=train30, selection=selection, gate=gate,
        plan=plan, choice=choice, should_stop=stop)
    if (capture_baseline(root) != baseline or legacy._hashes(
            map(Path, input_hashes)) != input_hashes or stop()):
        raise ValueError("Protected identity or original worker window changed")
    arm_output = output / arm
    atomic_json(arm_output / "summary.json", {
        "run": RUN, "arm": arm, "status": "pending_owner_exit",
        "complete": False, "training_complete": True,
        "safety_verified": True, "formal_data_modified": False,
        "updates_completed": 100, "selected_update": choice["update"],
        "screen_pending": screen, "actual_pid": os.getpid(),
        "test_days_read": False, "ect_action_filter": False})
    return 0


def _process_start_utc(pid: int) -> float | None:
    """Distinguish absent processes from PID reuse without enumerating/terminating."""
    if os.name != "nt" or type(pid) is not int or pid <= 0:
        raise ValueError("Positive Windows process identity required")
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    open_process = api.OpenProcess
    open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    open_process.restype = wintypes.HANDLE
    handle = open_process(0x1000, False, pid)
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:  # ERROR_INVALID_PARAMETER: process no longer exists.
            return None
        raise ctypes.WinError(error)
    try:
        get_times = api.GetProcessTimes
        get_times.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        get_times.restype = wintypes.BOOL
        created = wintypes.FILETIME()
        exited, kernel, user = (wintypes.FILETIME() for _ in range(3))
        if not get_times(handle, ctypes.byref(created), ctypes.byref(exited),
                         ctypes.byref(kernel), ctypes.byref(user)):
            raise ctypes.WinError(ctypes.get_last_error())
        ticks = (created.dwHighDateTime << 32) | created.dwLowDateTime
        return ticks / 10_000_000 - 11644473600
    finally:
        api.CloseHandle(handle)


def _same_process_still_active(pid: int, created: float) -> bool:
    actual = _process_start_utc(pid)
    return actual is not None and abs(actual - created) < 1.


def _claim_coordinator(stage: Path) -> dict:
    # mkdir is exclusive on Windows. A crashed reclaimer leaves a guard that
    # fails closed, rather than allowing another process to steal a live claim.
    guard = stage / "coordinator.reclaim.lockdir"
    try:
        guard.mkdir()
    except FileExistsError as error:
        raise RuntimeError("Coordinator claim inspection already in progress") from error
    try:
        return _claim_coordinator_guarded(stage)
    finally:
        guard.rmdir()


def _claim_coordinator_guarded(stage: Path) -> dict:
    claim_path = stage / "coordinator.claim"
    if claim_path.exists():
        old = _read(claim_path)
        if _same_process_still_active(old["pid"], old["created_utc"]):
            raise RuntimeError("A prior coordinator is still alive")
        for path in (stage / "sessions").glob("*/identity.json"):
            identity = _read(path)
            for pid_key, created_key in (("pid", "process_created_utc"),
                                         ("launcher_pid", "launcher_created_utc")):
                if _same_process_still_active(identity[pid_key],
                                              identity[created_key]):
                    raise RuntimeError("A prior owned worker or launcher is still alive")
        claim_path.rename(stage / f"coordinator-closed-{uuid.uuid4().hex}.json")
    claim = {"pid": os.getpid(), "created_utc": _process_start_utc(os.getpid()),
             "nonce": secrets.token_hex(16)}
    worker._publish_once(claim_path, claim)
    return claim


def coordinate(root: Path) -> int:
    """One persistent session sequentially owns each arm; never publishes itself."""
    root = Path(root).resolve()
    stage, output, checkpoints = stage_paths(root)
    config = _config(root)
    prior_budget = _read(stage / "budget.json")
    _require_fresh_coordinator_budget(prior_budget)
    claim = _claim_coordinator(stage)
    started = time.time()
    budget = _read(stage / "budget.json")
    budget.update(status="running", sessions=budget["sessions"] + 1,
                  owner_pid=os.getpid(), session_start_utc=started,
                  elapsed_seconds=max(float(budget["elapsed_seconds"]),
                                      started - config["epoch"]))
    atomic_json(stage / "budget.json", budget)
    atomic_json(stage / "coordinator_identity.json", claim)
    safe_close = False
    try:
        for arm in ARMS:
            if time.time() + 1800 >= config["no_new_compute"]:
                raise TimeoutError("Insufficient original window for next arm")
            session = f"{arm}-{uuid.uuid4().hex}"
            session_dir = stage / "sessions" / session
            session_dir.mkdir(parents=True)
            request = {"supervisor_pid": os.getpid(), "token": secrets.token_hex(16),
                       "arm": arm, "session": session}
            atomic_json(session_dir / "request.json", request)
            with (session_dir / "stdout.log").open("x", encoding="utf-8") as out, (
                    session_dir / "stderr.log").open("x", encoding="utf-8") as err:
                proof = execute_owned(
                    root,
                    [sys.executable, "-u", "-m",
                     "experiments.ppo_step_size_20261031", "worker",
                     "--root", str(root), "--arm", arm, "--session", session],
                    out=out, err=err, identity=session_dir / "identity.json",
                    ack=session_dir / "ack.json", token=request["token"],
                    timeout=_owned_timeout(config, now=time.time()),
                    cleanup_path=session_dir / "cleanup.json")
            atomic_json(session_dir / "owner_exit.json", proof)
            if (proof.get("returncode") != 0 or proof.get("actual_returncode") != 0
                    or proof.get("launcher_returncode") != 0
                    or proof.get("descendants_exited") is not True
                    or proof.get("descendant_cleanup_required") is not False
                    or _read(output / arm / "summary.json").get("status")
                    != "pending_owner_exit"):
                raise RuntimeError("Owned arm did not finish safely")
            atomic_json(stage / f"owner_exit_{arm}.json", {
                "session": session, "actual_pid": proof["owner_pid"],
                "actual_returncode": 0, "launcher_returncode": 0,
                "descendants_exited": True, "forced_cleanup": False})
            print(f"sealed_arm={arm}", flush=True)
        baseline = _read(stage / "baseline_before.json")
        inputs = _read(stage / "input_before.json")
        after = capture_baseline(root)
        if after != baseline or legacy._hashes(map(Path, inputs)) != inputs:
            raise ValueError("Source, old artifacts or inputs changed after pair")
        atomic_json(stage / "baseline_after.json", after)
        budget = _read(stage / "budget.json")
        budget.update(status="pending_coordinator_exit", owner_pid=None,
                      session_start_utc=None,
                      elapsed_seconds=max(float(budget["elapsed_seconds"]),
                                          time.time() - config["epoch"]) + 30.)
        atomic_json(stage / "budget.json", budget)
        atomic_json(output / "summary.json", {
            "run": RUN, "status": "pending_coordinator_exit",
            "complete": False, "training_complete": True,
            "safety_verified": True, "formal_data_modified": False,
            "test_days_read": False, "coordinator_pid": os.getpid()})
        atomic_json(stage / "coordinator_terminal.json", {
            "pid": os.getpid(), "created_utc": claim["created_utc"],
            "nonce": claim["nonce"], "expected_returncode": 0,
            "arms": list(ARMS), "status": "pending_actual_exit"})
        safe_close = True
        return 0
    except BaseException as error:
        # A failed stage cannot become a positive comparison without new proof.
        budget = _read(stage / "budget.json")
        budget.update(status="failed_no_comparison", complete=False,
                      elapsed_seconds=max(float(budget["elapsed_seconds"]),
                                          time.time() - config["epoch"]) + 30.)
        atomic_json(stage / "budget.json", budget)
        atomic_json(stage / "last_failure.json", {
            "type": type(error).__name__, "message": str(error),
            "coordinator_pid": os.getpid()})
        print(f"failed_no_comparison: {type(error).__name__}: {error}",
              file=sys.stderr, flush=True)
        return 1
    finally:
        if safe_close and _read(stage / "coordinator.claim") == claim:
            (stage / "coordinator.claim").unlink()


def _verify_owned_exit(session_dir: Path, identity: dict,
                       exit_row: dict) -> dict:
    """Cross-check the private Job proof, coordinator receipt and both PIDs."""
    proof = _read(Path(session_dir) / "owner_exit.json")
    if (exit_row.get("session") != Path(session_dir).name
            or type(identity.get("pid")) is not int
            or type(identity.get("launcher_pid")) is not int
            or type(identity.get("process_created_utc")) not in (int, float)
            or type(identity.get("launcher_created_utc")) not in (int, float)
            or proof.get("owner_pid") != identity["pid"]
            or exit_row.get("actual_pid") != identity["pid"]
            or proof.get("owner_exited") is not True
            or proof.get("timed_out") is not False
            or proof.get("actual_returncode") != 0
            or proof.get("launcher_returncode") != 0
            or proof.get("returncode") != 0
            or proof.get("descendants_exited") is not True
            or proof.get("descendant_cleanup_required") is not False
            or exit_row.get("actual_returncode") != proof["actual_returncode"]
            or exit_row.get("launcher_returncode") != proof["launcher_returncode"]
            or exit_row.get("descendants_exited") != proof["descendants_exited"]
            or exit_row.get("forced_cleanup") != proof["descendant_cleanup_required"]):
        raise ValueError("Private owned exit proof or coordinator receipt differs")
    for pid_key, created_key in (("pid", "process_created_utc"),
                                 ("launcher_pid", "launcher_created_utc")):
        if _same_process_still_active(identity[pid_key], identity[created_key]):
            raise ValueError("Owned worker or launcher still active")
    return proof


def _audit_arm(root: Path, arm: str, prepared: dict) -> tuple[dict, dict]:
    stage, output, checkpoints = stage_paths(root)
    plan = core.schedule(worker.SEED)
    folder = checkpoints / arm
    run = f"{RUN}/{arm}"
    latest = journal.verify_chain(
        folder / "journal", expected_run=run, expected_schedule=plan,
        through=100)
    current = latest
    training = prepared["training"]
    while current["update"] > 0:
        if (current["receipt"].get("top_k") != 5
                or current["receipt"].get("learning_rate") != worker.ARM_LR[arm]):
            raise ValueError("Committed learning rate or K=5 differs from arm")
        update = current["update"]
        indices = plan[(update - 1) * 16:update * 16]
        legacy.validate_original_rows(
            current["receipt"]["rows"],
            [training[index].instance_id for index in indices],
            [training[index].n_tasks for index in indices])
        previous_sha = current["manifest"]["previous_sha256"]
        path = journal._predecessor_path(
            folder / "journal", update=update - 1, digest=previous_sha)
        current = journal._record(folder / "journal", {
            "generation": path.parent.name, "generation_sha256": previous_sha,
            "update": update - 1})
    if (current["receipt"].get("top_k") != 5
            or current["receipt"].get("learning_rate") != worker.ARM_LR[arm]):
        raise ValueError("BC4 update0 learning rate or K=5 differs from arm")
    choice = worker.choose_only_after_full(
        folder / "journal", folder / "candidates", run=run, plan=plan)
    if _read(folder / "selection_choice.json") != choice:
        raise ValueError("Selected frozen milestone differs")
    endpoints = _read(folder / "endpoints.json")
    screen = legacy.screen_from_endpoints(choice["update"], endpoints)
    if _read(folder / "screen_pending.json") != screen:
        raise ValueError("TRAIN/VAL screening receipt differs")
    arm_summary = _read(output / arm / "summary.json")
    if (arm_summary.get("training_complete") is not True
            or arm_summary.get("safety_verified") is not True
            or arm_summary.get("formal_data_modified") is not False
            or arm_summary.get("test_days_read") is not False
            or arm_summary.get("updates_completed") != 100
            or arm_summary.get("selected_update") != choice["update"]):
        raise ValueError("Complete safe arm summary required")
    exit_row = _read(stage / f"owner_exit_{arm}.json")
    session_dir = stage / "sessions" / exit_row["session"]
    identity = _read(session_dir / "identity.json")
    request = _read(session_dir / "request.json")
    verify_ack(identity, request, _read(session_dir / "ack.json"))
    _verify_owned_exit(session_dir, identity, exit_row)
    return ({"updates": 100, "candidates": 6, "owner_exit0": True,
             "launcher_exit0": True, "descendants_exited": True,
             "forced_cleanup": False, "finite66": True,
             "complete720": True, "test_read": False},
            {"choice": choice, "screen": screen,
             "latest_generation_sha256": latest["generation_sha256"],
             "owner_exit": exit_row, "endpoints_sha256": sha(folder / "endpoints.json")})


def cross_screen(control_endpoints: dict, low_endpoints: dict,
                 *, chosen_update: int) -> dict:
    """The selected low-LR K5 model must beat both control and shared BC4."""
    if chosen_update not in core.CHECKPOINT_UPDATES:
        raise ValueError("Frozen selected update required")
    legacy.screen_from_endpoints(0, control_endpoints)
    legacy.screen_from_endpoints(0, low_endpoints)
    if control_endpoints["baseline"] != low_endpoints["baseline"]:
        raise ValueError("The two initial BC4 baseline endpoints differ")
    treatment = low_endpoints["selected"]
    comparisons = {}
    for label, reference in (
            ("bc4_k5", control_endpoints["baseline"]),
            ("control_lr3e5", control_endpoints["selected"])):
        gain = {split: reference[split]["total_tardiness"] -
                treatment[split]["total_tardiness"]
                for split in ("train30", "selection15", "gate30")}
        gain["validation45"] = gain["selection15"] + gain["gate30"]
        base_gate = reference["gate30"]["total_tardiness"]
        if base_gate <= 0:
            raise ValueError("Positive baseline gate tardiness required")
        per_day = [before["total_tardiness"] - after["total_tardiness"]
                   for before, after in zip(reference["gate30"]["days"],
                                            treatment["gate30"]["days"])]
        robust_gain = gain["gate30"] - max(per_day)
        passed = (gain["train30"] > 1e-8
                  and gain["gate30"] >= .02 * base_gate
                  and robust_gain > 1e-8)
        comparisons[label] = {
            "gain_minutes": gain,
            "gate_gain_percent": 100 * gain["gate30"] / base_gate,
            "gate_gain_excluding_best_day_minutes": robust_gain,
            "passed": bool(passed)}
    return {"passed": chosen_update > 0 and all(
                row["passed"] for row in comparisons.values()),
            "comparisons": comparisons, "selected_update": chosen_update,
            "single_seed_only": True, "test_evaluation": False}

def claim_finalizer(output: Path, *, session: int,
                    coordinator_pid: int) -> dict:
    """Exclusively consume the one allowed root publication attempt."""
    output = Path(output)
    if (type(session) is not int or session <= 0
            or type(coordinator_pid) is not int or coordinator_pid <= 0):
        raise ValueError("Actual observed coordinator identity required")
    output.mkdir(parents=True, exist_ok=True)
    attempt = output / "finalize.attempt.json"
    row = {"session": session, "coordinator_pid": coordinator_pid,
           "finalizer_pid": os.getpid(), "started_utc": time.time()}
    try:
        fd = os.open(attempt, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise FileExistsError("Final publication already attempted") from error
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(row, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    claim = output / "finalize.claim"
    fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(row, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    return row


def _finalize_claimed(root: Path, *, observed_session: int, observed_pid: int,
                      observed_returncode: int, extra_reserve: float) -> dict:
    """Audit and publish while an exclusive root finalizer claim is held."""
    root = Path(root).resolve()
    stage, output, _ = stage_paths(root)
    config = _config(root, allow_tail=True)
    budget = _read(stage / "budget.json")
    coord = _read(stage / "coordinator_identity.json")
    terminal = _read(stage / "coordinator_terminal.json")
    _validate_closed_budget(budget)
    _validate_closure_reserve(extra_reserve)
    if (budget.get("status") != "pending_coordinator_exit"
            or budget.get("session_start_utc") is not None
            or budget.get("epoch") != config["epoch"]
            or budget.get("deadline") != config["deadline"]
            or budget.get("no_new_compute") != config["no_new_compute"]
            or budget.get("limit_seconds") != LIMIT
            or coord.get("pid") != observed_pid
            or terminal != {"pid": coord["pid"],
                            "created_utc": coord["created_utc"],
                            "nonce": coord["nonce"],
                            "expected_returncode": 0,
                            "arms": list(ARMS),
                            "status": "pending_actual_exit"}
            or _same_process_still_active(coord["pid"], coord["created_utc"])):
        raise ValueError("Sealed original budget and exited coordinator required")
    now = time.time()
    elapsed = max(float(budget["elapsed_seconds"]),
                  now - config["epoch"]) + float(extra_reserve)
    if elapsed >= LIMIT or now + extra_reserve >= config["deadline"]:
        budget.update(status="failed_budget_closure", complete=False,
                      elapsed_seconds=elapsed, session_start_utc=None)
        atomic_json(stage / "budget.json", budget)
        raise TimeoutError("Original twelve-hour window cannot publish")
    baseline = _read(stage / "baseline_before.json")
    after = _read(stage / "baseline_after.json")
    inputs = _read(stage / "input_before.json")
    current = capture_baseline(root)
    input_current = legacy._hashes(map(Path, inputs))
    prepared = legacy.prepare_inputs(root, "cuda")
    arms, details = {}, {}
    for arm in ARMS:
        arms[arm], details[arm] = _audit_arm(root, arm, prepared)
    now = time.time()
    elapsed = max(float(budget["elapsed_seconds"]),
                  now - config["epoch"]) + float(extra_reserve)
    evidence = {
        "session_id": observed_session, "coordinator_pid": coord["pid"],
        "returncode": observed_returncode, "budget_elapsed": elapsed,
        "deadline": config["deadline"], "now": now,
        "source_unchanged": current["source"] == after["source"] == baseline["source"],
        "protected_unchanged": current["protected"] == after["protected"] == baseline["protected"],
        "prior_unchanged": current["prior"] == after["prior"] == baseline["prior"],
        "inputs_unchanged": input_current == inputs == prepared["input_hashes"],
        "parent_unchanged": sha(next(Path(key) for key in inputs if key.endswith(
            "best_validation.pt"))) == inputs[next(key for key in inputs if key.endswith(
            "best_validation.pt"))],
        "claims_clear": not (stage / "coordinator.claim").exists()
        and not list(stage.rglob("*.claim")),
        "arms": arms,
    }
    publication_gate(evidence, observed_session=observed_session,
                     observed_pid=observed_pid,
                     observed_returncode=observed_returncode)
    if time.time() + extra_reserve >= config["deadline"] or elapsed >= LIMIT:
        raise TimeoutError("Final audit consumed the reserved publication tail")
    cross = cross_screen(_read(Path(root) / "checkpoints" / RUN / "control_lr3e5" / "endpoints.json"),
                         _read(Path(root) / "checkpoints" / RUN / "low_lr1e5" / "endpoints.json"),
                         chosen_update=details["low_lr1e5"]["choice"]["update"])
    aggregate = {"run": RUN, "complete": False,
                 "comparison_pending": True,
                 "single_seed_only": True, "test_evaluation": False,
                 "cause_proven": False, "arms": details,
                 "cross_screen": cross,
                 "budget_elapsed_seconds": elapsed,
                 "source_sha256": sha(stage / "baseline_before.json"),
                 "input_sha256": sha(stage / "input_before.json")}
    atomic_json(output / "aggregate_pending.json", aggregate)
    if time.time() + 5 >= config["deadline"]:
        raise TimeoutError("Original deadline reached before positive publication")
    budget.update(status="pending_final_marker", complete=False, owner_pid=None,
                  session_start_utc=None, elapsed_seconds=elapsed)
    atomic_json(stage / "budget.json", budget)
    atomic_json(output / "summary.json", {
        "run": RUN, "status": "pending_final_marker", "complete": False,
        "training_complete": True, "safety_verified": True,
        "owner_exit_verified": True, "coordinator_exit_verified": True,
        "formal_data_modified": False, "test_days_read": False,
        "aggregate_pending_sha256": sha(output / "aggregate_pending.json")})
    if (time.time() + 5 >= config["deadline"]
            or time.time() - config["epoch"] >= elapsed
            or _read(output / "finalize.claim")["session"] != observed_session):
        raise TimeoutError("Reserved publication tail expired before commit marker")
    _write_final_marker(output / "complete.json", {
        "complete": True, "aggregate_sha256": sha(output / "aggregate_pending.json"),
        "summary_sha256": sha(output / "summary.json"),
        "budget_sha256": sha(stage / "budget.json"),
        "epoch": config["epoch"], "budget_elapsed": elapsed,
        "deadline": config["deadline"],
        "training_complete": True, "safety_verified": True,
        "owner_exit_verified": True, "coordinator_exit_verified": True,
        "formal_data_modified": False})
    read_complete(output, deadline=config["deadline"])
    if time.time() - config["epoch"] >= elapsed:
        raise TimeoutError("Positive marker exceeded original wall-clock budget")
    return {**aggregate, "complete": True, "comparison_pending": False}


def finalize(root: Path, *, observed_session: int, observed_pid: int,
             observed_returncode: int, extra_reserve: float) -> dict:
    """Root-only one-use publication after witnessing coordinator tool exit0."""
    root = Path(root).resolve()
    stage, output, _ = stage_paths(root)
    config = _config(root, allow_tail=True)
    claim = claim_finalizer(output, session=observed_session,
                            coordinator_pid=observed_pid)
    published = False
    try:
        result = _finalize_claimed(
            root, observed_session=observed_session,
            observed_pid=observed_pid,
            observed_returncode=observed_returncode,
            extra_reserve=extra_reserve)
        published = True
        return result
    finally:
        if not published:
            now = time.time()
            budget = _read(stage / "budget.json")
            budget.update(status="failed_no_comparison", complete=False,
                          owner_pid=None, session_start_utc=None,
                          elapsed_seconds=max(float(budget.get("elapsed_seconds", 0)),
                                              now - config["epoch"]) + 5.)
            atomic_json(stage / "budget.json", budget)
            if (output / "summary.json").exists():
                summary = _read(output / "summary.json")
                summary.update(status="failed_no_comparison", complete=False,
                               safety_verified=False,
                               coordinator_exit_verified=False)
                atomic_json(output / "summary.json", summary)
            if (output / "complete.json").exists():
                atomic_json(output / "complete.json", {
                    "complete": False, "status": "failed_no_comparison"})
        claim_path = output / "finalize.claim"
        if claim_path.exists():
            if _read(claim_path) != claim:
                raise ValueError("Finalizer ownership changed during closure")
            claim_path.unlink()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight", "coordinate", "worker"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm")
    parser.add_argument("--session")
    args = parser.parse_args(argv)
    if args.mode == "worker":
        return worker_main(args.root, arm=args.arm, session=args.session)
    if args.mode == "preflight":
        preflight(args.root)
        return 0
    return coordinate(args.root)


if __name__ == "__main__":
    raise SystemExit(main())

