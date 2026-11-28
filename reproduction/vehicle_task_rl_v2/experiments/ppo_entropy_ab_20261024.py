"""Single-factor, owned full-pool PPO entropy comparison."""

import math
import os
import secrets
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from experiments import ppo_fullpool_longrun_20261024 as legacy
from experiments.ppo_progress_batch_probe_20261009 import OwnedWindowsJob


RUN = "ppo_entropy_ab_20261024"
EPOCH = 1792827900
DEADLINE = 1792871100
NO_NEW_COMPUTE = 1792867500
ARMS = {
    "control_entropy_001": ("ppo_entropy_control_20261024", 0.01),
    "zero_entropy_000": ("ppo_entropy_zero_20261024", 0.0),
}


def arm_config(arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError("Unplanned entropy arm")
    run, entropy = ARMS[arm]
    return {
        "run": run, "entropy_coefficient": entropy,
        "seed": 24102301, "updates": 100,
        "episodes_per_update": 16,
        "epoch": EPOCH, "deadline": DEADLINE,
        "no_new_compute": NO_NEW_COMPUTE,
        "parent_sha256": legacy.PARENT_SHA,
    }


def verify_optimizer_entropy(value: float, arm: str) -> bool:
    expected = arm_config(arm)["entropy_coefficient"]
    if type(value) not in (int, float) or not math.isfinite(value) or value != expected:
        raise ValueError("Actual PPO entropy coefficient differs from frozen arm")
    return True


def prior_paths(root: Path) -> tuple[Path, ...]:
    root = Path(root).resolve()
    excluded = {RUN, *(run for run, _ in ARMS.values())}
    paths = []
    for name in ("results", "checkpoints", "experiments", "tests", "snapshots"):
        folder = root / name
        if folder.exists():
            paths.extend(path for path in folder.rglob("*") if path.is_file()
                         and not any(path.is_relative_to(folder / item) for item in excluded)
                         and not legacy._is_test_bytes(path)
                         and (name in ("results", "checkpoints", "snapshots")
                              or path.suffix == ".py"))
    diagnostics = root / "diagnostics"
    if diagnostics.exists():
        for folder in diagnostics.iterdir():
            if folder.is_dir() and folder.name not in excluded:
                paths.extend(path for path in folder.iterdir() if path.is_file()
                             and not legacy._is_test_bytes(path)
                             and path.suffix.lower() in (".json", ".md", ".py", ".yaml", ".yml"))
    own = set(source_paths(root))
    return tuple(sorted(set(paths) - own))


def source_paths(root: Path) -> tuple[Path, ...]:
    root = Path(root).resolve()
    own = (
        root / "experiments/ppo_entropy_ab_20261024.py",
        root / "tests/day/test_ppo_entropy_ab_20261024.py",
        root / "docs/superpowers/specs/2026-10-24-ppo-entropy-ab-design.md",
        root / "docs/superpowers/plans/2026-10-24-ppo-entropy-ab.md",
    )
    return tuple(sorted(set((*own, *ORIGINAL_SOURCE_PATHS(root)))))


ORIGINAL_SOURCE_PATHS = legacy.source_paths
ORIGINAL_PRIOR_PATHS = legacy.prior_paths
ORIGINAL_ATOMIC_JSON = legacy.atomic_json
ORIGINAL_MAKE_PPO = legacy.core.make_ppo


def stage_paths(root: Path, arm: str | None = None) -> tuple[Path, Path]:
    root = Path(root).resolve()
    run = RUN if arm is None else arm_config(arm)["run"]
    return root / "diagnostics" / run, root / "results" / run


def arm_artifact_paths(root: Path, arm: str) -> tuple[Path, ...]:
    root = Path(root).resolve()
    stage, output = stage_paths(root, arm)
    checkpoints = root / "checkpoints" / arm_config(arm)["run"]
    return tuple(sorted(path for folder in (stage, output, checkpoints)
                        if folder.exists() for path in folder.rglob("*")
                        if path.is_file()))


def seal_arm_artifacts(root: Path, arm: str) -> dict:
    paths = arm_artifact_paths(root, arm)
    if not paths:
        raise ValueError("Cannot seal empty entropy arm")
    return legacy._hashes(paths)


def verify_arm_artifacts(root: Path, arm: str, manifest: dict) -> bool:
    if type(manifest) is not dict or seal_arm_artifacts(root, arm) != manifest:
        raise ValueError("Finalized entropy arm artifact identity changed")
    return True


def planned_budget(run: str) -> dict:
    return {"run": run, "epoch": EPOCH, "deadline": DEADLINE,
            "no_new_compute": NO_NEW_COMPUTE, "limit_seconds": DEADLINE - EPOCH,
            "status": "planned", "sessions": 0, "owner_pid": None,
            "session_start_utc": None, "elapsed_seconds": 0., "complete": False}


def verify_worker_identity(row: dict, *, arm: str, child_pid: int,
                           parent_pid: int, nonce: str) -> bool:
    arm_config(arm)
    if (type(child_pid) is not int or child_pid <= 0
            or type(parent_pid) is not int or parent_pid <= 0
            or child_pid == parent_pid or not nonce
            or row != {"actual_pid": child_pid, "parent_pid": parent_pid,
                       "nonce": nonce, "arm": arm}):
        raise ValueError("Actual child PID, parent PID and nonce must match")
    return True


def verify_owner_exit(row: dict, *, expected_pid: int) -> bool:
    if (type(expected_pid) is not int or expected_pid <= 0
            or row != {"actual_pid": expected_pid, "actual_returncode": 0,
                       "descendants_exited": True, "forced_cleanup": False}):
        raise ValueError("Actual owner exit0 and clean descendants required")
    return True


def pair_ready(control: dict, zero: dict, *, now: float,
               claims_clear: bool) -> bool:
    expected = {"complete": True, "training_complete": True,
                "safety_verified": True, "formal_data_modified": False,
                "updates_completed": 100}
    if (not isinstance(control, dict) or not isinstance(zero, dict)
            or any(row.get(key) != value for row in (control, zero)
                   for key, value in expected.items())
            or claims_clear is not True):
        raise ValueError("Both sealed arms and clear claims required")
    if not math.isfinite(now) or now < EPOCH or now + 1200 >= DEADLINE:
        raise TimeoutError("Original pair publication tail unavailable")
    return True


def pair_screen(control: dict, zero: dict, *, control_update: int,
                zero_update: int) -> dict:
    """Certify aligned TRAIN/VAL comparisons; selection is already frozen."""
    if (not isinstance(control, dict) or not isinstance(zero, dict)
            or control.get("baseline") != zero.get("baseline")):
        raise ValueError("Both arms require identical sealed BC4 endpoints")
    control_vs_bc4 = legacy.screen_from_endpoints(control_update, control)
    zero_vs_bc4 = legacy.screen_from_endpoints(zero_update, zero)
    zero_vs_control = legacy.screen_from_endpoints(zero_update, {
        "baseline": control["selected"], "selected": zero["selected"]})
    return {"passed": bool(zero_vs_bc4["passed"] and zero_vs_control["passed"]),
            "control_vs_bc4": control_vs_bc4,
            "zero_vs_bc4": zero_vs_bc4,
            "zero_vs_control": zero_vs_control,
            "single_seed_only": True, "test_evaluation": False}


def coordinator_exit_gate(row: dict, *, observed_pid: int,
                          observed_session: int, observed_returncode: int,
                          nonce: str, process_alive: bool) -> bool:
    if (type(observed_pid) is not int or observed_pid <= 0
            or type(observed_session) is not int or observed_session <= 0
            or observed_returncode != 0 or process_alive is not False
            or row != {"actual_pid": observed_pid, "returncode": 0,
                       "nonce": nonce, "session_id": observed_session}):
        raise ValueError("Actual matching coordinator exit0 is required")
    return True


def commit_pair(stage: Path, output: Path, aggregate: dict, *, elapsed: float,
                before_summary=None) -> dict:
    """Budget first, affirmative summary last; retract on any publication fault."""
    stage, output = Path(stage), Path(output)
    budget = legacy._read(stage / "budget.json")
    summary = legacy._read(output / "summary.json")
    if (budget.get("status") != "pending_coordinator_exit"
            or summary.get("status") != "verified_pending_coordinator_exit"
            or summary.get("complete") is not False or "aggregate" in summary
            or not math.isfinite(elapsed) or elapsed >= DEADLINE - EPOCH):
        raise ValueError("Only pending pair in original window can publish")
    try:
        budget.update(status="complete", complete=True, elapsed_seconds=float(elapsed))
        legacy.atomic_json(stage / "budget.json", budget)
        if before_summary is not None:
            before_summary()
        summary.update(status="complete", complete=True,
                       coordinator_exit_verified=True,
                       aggregate=aggregate, elapsed_seconds=float(elapsed))
        legacy.atomic_json(output / "summary.json", summary)
        return summary
    except BaseException:
        budget.update(status="failed_closure", complete=False)
        summary.pop("aggregate", None)
        summary.update(status="failed_no_comparison", complete=False,
                       coordinator_exit_verified=False)
        legacy.atomic_json(stage / "budget.json", budget)
        legacy.atomic_json(output / "summary.json", summary)
        raise


def verify_protocol(protocol: dict, arm: str) -> bool:
    frozen = arm_config(arm)
    if (protocol.get("run") != frozen["run"]
            or protocol.get("entropy_arm") != arm
            or protocol.get("entropy_coefficient") != frozen["entropy_coefficient"]
            or protocol.get("seed") != frozen["seed"]
            or protocol.get("parent_sha256") != frozen["parent_sha256"]
            or protocol.get("updates") != frozen["updates"]
            or protocol.get("episodes_per_update") != frozen["episodes_per_update"]
            or protocol.get("test_days_read") is not False):
        raise ValueError("Frozen entropy arm protocol differs")
    return True


def verify_arm(root: Path, arm: str, *, expected_pid: int) -> dict:
    stage, output = stage_paths(root, arm)
    protocol = legacy._read(output / "protocol.json")
    verify_protocol(protocol, arm)
    identity = legacy._read(stage / "owner_identity.json")
    summary = legacy._read(output / "summary.json")
    if (identity.get("actual_pid") != expected_pid
            or summary.get("actual_pid") != expected_pid
            or summary.get("status") != "verified_pending_owner_exit"
            or summary.get("complete") is not False
            or summary.get("training_complete") is not True
            or summary.get("safety_verified") is not True
            or summary.get("formal_data_modified") is not False
            or summary.get("updates_completed") != 100
            or (stage / "owner.claim").exists()
            or any((output / name).exists() for name in ("run.lock", "run.lock.claim"))):
        raise ValueError("Arm did not finish 100 safe original updates")
    return {"protocol": protocol, "identity": identity, "summary": summary}


def worker_main(root: Path, arm: str, *, nonce: str) -> int:
    """Do not claim an arm or touch training until the parent binds a Job."""
    root = Path(root).resolve()
    arm_config(arm)
    stage, _ = stage_paths(root)
    parent = legacy._read(stage / "coordinator.claim")
    if parent.get("nonce") != nonce or type(parent.get("pid")) is not int:
        raise ValueError("Coordinator nonce unavailable")
    identity = {"actual_pid": os.getpid(), "parent_pid": parent["pid"],
                "nonce": nonce, "arm": arm}
    legacy.atomic_json(stage / f"worker_identity_{arm}.json", identity)
    ack_path = stage / f"worker_ack_{arm}.json"
    until = time.monotonic() + 120.
    while not ack_path.exists():
        if time.monotonic() >= until or time.time() >= NO_NEW_COMPUTE:
            raise TimeoutError("No actual-process Job ACK; no training started")
        time.sleep(.05)
    if legacy._read(ack_path) != identity:
        raise ValueError("Worker ACK identity differs")
    with activate_arm(root, arm):
        return legacy.run_owned(root)


def own_child(root: Path, arm: str, *, nonce: str,
              timeout: float) -> dict:
    """Witness actual Python exit with its Windows process handle and private Job."""
    if os.name != "nt" or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Finite Windows owned-child window required")
    root = Path(root).resolve()
    stage, _ = stage_paths(root)
    identity_path = stage / f"worker_identity_{arm}.json"
    ack_path = stage / f"worker_ack_{arm}.json"
    if identity_path.exists() or ack_path.exists():
        raise FileExistsError("One worker launch per frozen arm")
    out_path = stage / f"{arm}.stdout.log"
    err_path = stage / f"{arm}.stderr.log"
    child, job = None, None
    started = time.monotonic()
    try:
        with out_path.open("x", encoding="utf-8") as out, err_path.open("x", encoding="utf-8") as err:
            child = subprocess.Popen(
                [sys.executable, "-u", "-m", "experiments.ppo_entropy_ab_20261024",
                 "worker", "--root", str(root), "--arm", arm, "--nonce", nonce],
                cwd=root, stdout=out, stderr=err)
        until = time.monotonic() + min(timeout, 120.)
        while not identity_path.exists():
            if child.poll() is not None:
                raise RuntimeError("Owned Python exited before Job ACK")
            if time.monotonic() >= until:
                raise TimeoutError("Owned Python identity unavailable")
            time.sleep(.05)
        identity = legacy._read(identity_path)
        verify_worker_identity(identity, arm=arm, child_pid=child.pid,
                               parent_pid=os.getpid(), nonce=nonce)
        # Popen._handle is the actual Python process handle; no PID reopen race.
        job = OwnedWindowsJob(child._handle)
        legacy.atomic_json(ack_path, identity)
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("Original child window elapsed before completion")
        code = child.wait(timeout=remaining)
        settled = time.monotonic() + 2.
        while job.active() and time.monotonic() < settled:
            time.sleep(.05)
        if job.active():
            job.terminate()
            raise RuntimeError("Owned descendant remained after actual owner exit")
        row = {"actual_pid": child.pid, "actual_returncode": code,
               "descendants_exited": True, "forced_cleanup": False}
        verify_owner_exit(row, expected_pid=child.pid)
        return row
    except BaseException:
        if job is not None and job.active():
            job.terminate()
        elif child is not None and child.poll() is None:
            child.terminate()
        if child is not None:
            try:
                child.wait(timeout=10.)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10.)
        raise
    finally:
        if job is not None:
            job.close()


@contextmanager
def activate_arm(root: Path, arm: str):
    """Bind sealed legacy helpers in this isolated process, never edit old source."""
    root = Path(root).resolve()
    frozen = arm_config(arm)
    if not root.is_dir():
        raise ValueError("Existing workspace required")
    saved = (legacy.RUN, legacy.EPOCH, legacy.DEADLINE,
             legacy.NO_NEW_COMPUTE, legacy.source_paths,
             legacy.prior_paths, legacy.atomic_json, legacy.core.make_ppo)

    def write_arm_json(path, payload):
        path = Path(path)
        if path.name == "protocol.json" and path.parent == root / "results" / frozen["run"]:
            if (payload.get("run") != frozen["run"]
                    or payload.get("entropy_coefficient") != 0.01):
                raise ValueError("Unexpected inherited entropy protocol")
            payload = {**payload, "entropy_coefficient": frozen["entropy_coefficient"],
                       "entropy_arm": arm}
            verify_protocol(payload, arm)
        return ORIGINAL_ATOMIC_JSON(path, payload)

    def make_arm_ppo(parent, schema, should_stop=lambda: False):
        state = ORIGINAL_MAKE_PPO(parent, schema, should_stop)
        trainer = state["ppo"]
        if trainer.entropy_coefficient != 0.01 or state["optimizer"].state:
            raise ValueError("Inherited original PPO optimizer differs")
        trainer.entropy_coefficient = frozen["entropy_coefficient"]
        verify_optimizer_entropy(trainer.entropy_coefficient, arm)
        return state

    legacy.RUN = frozen["run"]
    legacy.EPOCH, legacy.DEADLINE = EPOCH, DEADLINE
    legacy.NO_NEW_COMPUTE = NO_NEW_COMPUTE
    legacy.source_paths, legacy.prior_paths = source_paths, prior_paths
    legacy.atomic_json, legacy.core.make_ppo = write_arm_json, make_arm_ppo
    try:
        yield
    finally:
        (legacy.RUN, legacy.EPOCH, legacy.DEADLINE,
         legacy.NO_NEW_COMPUTE, legacy.source_paths,
         legacy.prior_paths, legacy.atomic_json, legacy.core.make_ppo) = saved


def run_arm(root: Path, arm: str, *, nonce: str) -> int:
    return worker_main(root, arm, nonce=nonce)


def coordinate(root: Path) -> int:
    """One persistent owner sequentially runs and closes two separate arms."""
    root = Path(root).resolve()
    stage, output = stage_paths(root)
    if (stage.exists() or output.exists()
            or any(stage_paths(root, arm)[0].exists() or stage_paths(root, arm)[1].exists()
                   or (root / "checkpoints" / arm_config(arm)["run"]).exists()
                   for arm in ARMS)):
        raise FileExistsError("The entropy pair is one-use and cannot be resumed")
    if time.time() < EPOCH or time.time() + 7200 >= NO_NEW_COMPUTE:
        raise TimeoutError("Original window cannot contain two fresh arms")
    stage.mkdir(parents=True)
    output.mkdir(parents=True)
    nonce = secrets.token_hex(16)
    claim = {"pid": os.getpid(), "nonce": nonce}
    claim_path = stage / "coordinator.claim"
    fd = os.open(claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        import json
        json.dump(claim, stream)
    budget = planned_budget(RUN)
    started = time.time()
    budget.update(status="running", sessions=1, owner_pid=os.getpid(),
                  session_start_utc=started, elapsed_seconds=max(0., started - EPOCH))
    legacy.atomic_json(stage / "budget.json", budget)
    legacy.atomic_json(stage / "coordinator_identity.json", {**claim, "started_utc": started})
    legacy.atomic_json(output / "summary.json", {
        "run": RUN, "status": "running", "complete": False,
        "training_complete": False, "safety_verified": False,
        "formal_data_modified": False, "test_days_read": False,
        "coordinator_pid": os.getpid(), "nonce": nonce})
    succeeded = False
    try:
        with activate_arm(root, "control_entropy_001"):
            baseline = legacy.capture_baseline(root)
        for name, value in baseline.items():
            legacy.atomic_json(stage / "snapshots" / f"{name}_before.json", value)
        exits = {}
        for arm in ARMS:
            if time.time() + 3600 >= NO_NEW_COMPUTE:
                raise TimeoutError("No original window for the next complete arm")
            arm_stage, _ = stage_paths(root, arm)
            arm_stage.mkdir(parents=True)
            legacy.atomic_json(arm_stage / "budget.json",
                               planned_budget(arm_config(arm)["run"]))
            remaining = DEADLINE - time.time() - 1800
            if remaining <= 0:
                raise TimeoutError("Insufficient original exit/publication tail")
            exit_row = own_child(root, arm, nonce=nonce, timeout=remaining)
            exits[arm] = exit_row
            owner = legacy._read(arm_stage / "owner_identity.json")
            legacy.atomic_json(arm_stage / "owner_exit.json", {
                "session_id": exit_row["actual_pid"],
                "actual_pid": exit_row["actual_pid"], "returncode": 0,
                "nonce": owner["nonce"]})
            with activate_arm(root, arm):
                verify_arm(root, arm, expected_pid=exit_row["actual_pid"])
                legacy.finalize(
                    root, observed_session=exit_row["actual_pid"],
                    observed_pid=exit_row["actual_pid"], observed_returncode=0,
                    expected_source_gate_sha256=legacy.sha(arm_stage / "source_gate.json"),
                    extra_reserve=1200.)
            legacy.atomic_json(stage / f"arm_seal_{arm}.json",
                               seal_arm_artifacts(root, arm))
            print(f"sealed_arm={arm}", flush=True)
        control_stage, control_out = stage_paths(root, "control_entropy_001")
        zero_stage, zero_out = stage_paths(root, "zero_entropy_000")
        control_summary = legacy._read(control_out / "summary.json")
        zero_summary = legacy._read(zero_out / "summary.json")
        pair_ready(control_summary, zero_summary, now=time.time(), claims_clear=True)
        pending = pair_screen(
            legacy._read(control_out / "endpoints.json"),
            legacy._read(zero_out / "endpoints.json"),
            control_update=legacy._read(control_out / "selection_choice.json")["update"],
            zero_update=legacy._read(zero_out / "selection_choice.json")["update"])
        with activate_arm(root, "control_entropy_001"):
            after = legacy.capture_baseline(root)
        if baseline != after:
            raise ValueError("Source, old protected or prior identity changed")
        for name, value in after.items():
            legacy.atomic_json(stage / "snapshots" / f"{name}_after.json", value)
        legacy.atomic_json(stage / "owner_exits.json", exits)
        legacy.atomic_json(output / "pair_pending.json", pending)
        summary = legacy._read(output / "summary.json")
        summary.update(status="verified_pending_coordinator_exit",
                       training_complete=True, safety_verified=True,
                       formal_data_modified=False,
                       arm_seal_sha256={arm: legacy.sha(stage / f"arm_seal_{arm}.json")
                                        for arm in ARMS},
                       arm_runs=[arm_config(arm)["run"] for arm in ARMS])
        legacy.atomic_json(output / "summary.json", summary)
        succeeded = True
        return 0
    except BaseException as error:
        summary = legacy._read(output / "summary.json")
        summary.pop("aggregate", None)
        summary.update(status="failed_no_comparison", complete=False,
                       safety_verified=False,
                       error=f"{type(error).__name__}: {error}")
        legacy.atomic_json(output / "summary.json", summary)
        raise
    finally:
        budget = legacy._read(stage / "budget.json")
        budget.update(status="pending_coordinator_exit" if succeeded else "failed",
                      owner_pid=None, session_start_utc=None, complete=False,
                      elapsed_seconds=max(float(budget["elapsed_seconds"]),
                                          time.time() - EPOCH) + 5.)
        legacy.atomic_json(stage / "budget.json", budget)
        if legacy._read(claim_path) != claim:
            raise ValueError("Coordinator claim changed")
        claim_path.unlink()


def finalize_pair(root: Path, *, observed_session: int, observed_pid: int,
                  observed_returncode: int, extra_reserve: float = 1200.) -> dict:
    """Only the root's actual coordinator-session exit observation can publish."""
    root = Path(root).resolve()
    stage, output = stage_paths(root)
    attempt = stage / "finalize.attempt.json"
    fd = os.open(attempt, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        import json
        json.dump({"session": observed_session, "pid": observed_pid}, stream)
    published = False
    try:
        identity = legacy._read(stage / "coordinator_identity.json")
        row = {"actual_pid": observed_pid, "returncode": observed_returncode,
               "nonce": identity["nonce"], "session_id": observed_session}
        coordinator_exit_gate(
            row, observed_pid=observed_pid, observed_session=observed_session,
            observed_returncode=observed_returncode, nonce=identity["nonce"],
            process_alive=legacy.process_alive(observed_pid))
        if identity.get("pid") != observed_pid or (stage / "coordinator.claim").exists():
            raise ValueError("Coordinator owner identity or claim differs")
        legacy.atomic_json(stage / "coordinator_exit.json", row)
        budget, summary = legacy._read(stage / "budget.json"), legacy._read(output / "summary.json")
        if (budget.get("epoch") != EPOCH or budget.get("deadline") != DEADLINE
                or budget.get("sessions") != 1 or budget.get("owner_pid") is not None
                or budget.get("session_start_utc") is not None
                or summary.get("status") != "verified_pending_coordinator_exit"
                or summary.get("complete") is not False
                or summary.get("training_complete") is not True
                or summary.get("safety_verified") is not True
                or summary.get("formal_data_modified") is not False
                or summary.get("test_days_read") is not False):
            raise ValueError("Pair evidence is not pending safe completion")
        arms = tuple(ARMS)
        arm_summaries = {}
        for arm in arms:
            arm_stage, arm_out = stage_paths(root, arm)
            seal_path = stage / f"arm_seal_{arm}.json"
            if (summary.get("arm_seal_sha256", {}).get(arm) != legacy.sha(seal_path)
                    or not verify_arm_artifacts(root, arm, legacy._read(seal_path))):
                raise ValueError("Finalized entropy arm seal differs")
            row = legacy._read(arm_stage / "owner_exit.json")
            exit_row = legacy._read(stage / "owner_exits.json").get(arm)
            verify_owner_exit(exit_row, expected_pid=exit_row["actual_pid"])
            if (row.get("actual_pid") != exit_row["actual_pid"]
                    or row.get("returncode") != 0
                    or row.get("session_id") != exit_row["actual_pid"]
                    or (arm_stage / "owner.claim").exists()
                    or any((arm_out / name).exists() for name in ("run.lock", "run.lock.claim"))):
                raise ValueError("Arm owner/lock exit evidence differs")
            arm_summaries[arm] = legacy._read(arm_out / "summary.json")
            verify_protocol(legacy._read(arm_out / "protocol.json"), arm)
        pair_ready(arm_summaries[arms[0]], arm_summaries[arms[1]],
                   now=time.time(), claims_clear=True)
        control_out = stage_paths(root, arms[0])[1]
        zero_out = stage_paths(root, arms[1])[1]
        pending = pair_screen(
            legacy._read(control_out / "endpoints.json"),
            legacy._read(zero_out / "endpoints.json"),
            control_update=legacy._read(control_out / "selection_choice.json")["update"],
            zero_update=legacy._read(zero_out / "selection_choice.json")["update"])
        if pending != legacy._read(output / "pair_pending.json"):
            raise ValueError("Paired frozen endpoint comparison changed")
        before = {name: legacy._read(stage / "snapshots" / f"{name}_before.json")
                  for name in ("source", "protected", "prior")}
        after = {name: legacy._read(stage / "snapshots" / f"{name}_after.json")
                 for name in ("source", "protected", "prior")}
        with activate_arm(root, "control_entropy_001"):
            current = legacy.capture_baseline(root)
        if before != after or current != before:
            raise ValueError("Pair source/protected/prior identity changed")
        reserve = max(1200., float(extra_reserve))
        now = time.time()
        elapsed = max(float(budget["elapsed_seconds"]), now - EPOCH) + reserve
        if (not math.isfinite(elapsed) or elapsed >= DEADLINE - EPOCH
                or now + reserve >= DEADLINE):
            raise TimeoutError("Original pair closure budget exhausted")
        result = commit_pair(stage, output, pending, elapsed=elapsed)
        if time.time() >= DEADLINE or time.time() - EPOCH >= elapsed:
            raise TimeoutError("Pair publication exceeded reserved closure tail")
        published = True
        return {"complete": True, "passed": result["aggregate"]["passed"],
                "elapsed_seconds": elapsed}
    finally:
        if not published and (output / "summary.json").exists():
            row = legacy._read(output / "summary.json")
            row.pop("aggregate", None)
            row.update(status="failed_no_comparison", complete=False,
                       safety_verified=False, coordinator_exit_verified=False)
            legacy.atomic_json(output / "summary.json", row)
            if (stage / "budget.json").exists():
                budget = legacy._read(stage / "budget.json")
                if budget.get("owner_pid") is None:
                    budget.update(status="failed_closure", complete=False,
                                  elapsed_seconds=max(float(budget.get("elapsed_seconds", 0)),
                                                      time.time() - EPOCH) + 5.)
                    legacy.atomic_json(stage / "budget.json", budget)


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("worker", "coordinate", "finalize"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--arm", choices=tuple(ARMS))
    parser.add_argument("--nonce")
    parser.add_argument("--observed-session", type=int)
    parser.add_argument("--observed-pid", type=int)
    parser.add_argument("--observed-returncode", type=int)
    parser.add_argument("--extra-reserve", type=float, default=1200.)
    args = parser.parse_args(argv)
    if args.command == "worker":
        if args.arm is None or args.nonce is None:
            parser.error("Worker requires frozen arm and coordinator nonce")
        return run_arm(args.root, args.arm, nonce=args.nonce)
    if args.command == "coordinate":
        if args.arm is not None or args.nonce is not None:
            parser.error("Coordinator cannot override an arm or nonce")
        return coordinate(args.root)
    if (args.observed_session is None or args.observed_pid is None
            or args.observed_returncode is None):
        parser.error("Actual observed coordinator session/PID/returncode required")
    result = finalize_pair(
        args.root, observed_session=args.observed_session,
        observed_pid=args.observed_pid,
        observed_returncode=args.observed_returncode,
        extra_reserve=args.extra_reserve)
    print({"complete": result["complete"], "passed": result["passed"],
           "elapsed_seconds": result["elapsed_seconds"]}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
