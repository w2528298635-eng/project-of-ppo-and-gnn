"""Fresh, independently budgeted entry for the approved paired PPO A/B."""

from contextlib import contextmanager
import json
import math
from pathlib import Path
import re
import time

from experiments import ppo_paired_advantage_20261013 as gate
from experiments import ppo_paired_advantage_run_20261013 as prior
from experiments.critic_probe.runner import atomic_json
from experiments.critic_probe.trajectory import sha


RUN = "ppo_paired_advantage_retest_20261014"
EPOCH = 1791908976
DEADLINE = EPOCH + 18000
NO_NEW_COMPUTE = DEADLINE - 1200

_FORMAL_SOURCES = (
    "experiments/ppo_paired_advantage_run_20261013.py",
    "tests/day/test_ppo_paired_advantage_run_20261013.py",
    "tests/day/test_ppo_paired_advantage_lifecycle_20261013.py",
    "experiments/ppo_progress_batch_probe_20261009.py",
    "experiments/ppo_progress_kernel_20261009.py",
)


def can_start_formal(now):
    if not math.isfinite(now) or now < EPOCH or DEADLINE - now < 7200:
        raise TimeoutError("Five-hour authorization cannot fit the formal A/B and closure")
    return True


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _validate_inherited_gate(old_output, report):
    rows = [_read(old_output / f"gate-{number:03d}.json") for number in range(48)]
    checked = gate.screen_gate(rows)
    if any(checked[key] != report.get(key) for key in checked):
        raise ValueError("Inherited gate rows disagree with the sealed report")


def prepare(root):
    """Seal a new output namespace around the completed, immutable TRAIN gate."""
    root = Path(root).resolve()
    old_output = root / "results" / gate.RUN
    old_stage = root / "diagnostics" / gate.RUN
    output = root / "results" / RUN
    stage = root / "diagnostics" / RUN
    if output.exists() or (stage / "source_gate.json").exists():
        raise FileExistsError("The independent stage is already prepared or attempted")
    budget = _read(stage / "budget.json")
    if (budget.get("epoch") != EPOCH or budget.get("deadline") != DEADLINE
            or budget.get("limit_seconds") != 18000
            or budget.get("status") != "preparing"
            or budget.get("formal_worker_sessions") != 0
            or budget.get("session_start_utc") is not None):
        raise ValueError("Frozen five-hour authorization differs")
    if not EPOCH <= time.time() < NO_NEW_COMPUTE:
        raise TimeoutError("New-stage preparation window closed")
    old_summary = _read(old_output / "summary.json")
    old_budget = _read(old_stage / "budget.json")
    report_bytes = (old_output / "gate_report.json").read_bytes()
    report = json.loads(report_bytes)
    if (old_summary.get("status") != "failed_no_comparison"
            or old_summary.get("complete") is not False
            or old_summary.get("training_started") is not False
            or old_summary.get("formal_worker_sessions") != 0
            or old_budget.get("session_start_utc") is not None
            or old_budget.get("complete") is not False
            or old_summary.get("gate_report_sha256") != sha(old_output / "gate_report.json")
            or report.get("passed") is not True or report.get("pairs") != 48
            or report.get("non_tie_pairs", 0) < 4
            or report.get("informative_days", 0) < 3
            or report.get("informative_scales", 0) < 2
            or report.get("test_days_read") is not False):
        raise ValueError("Original failed stage or TRAIN gate identity differs")
    _validate_inherited_gate(old_output, report)
    inherited = {**report["source_sha256"], **report["input_sha256"]}
    for name, expected in inherited.items():
        path = Path(name).resolve()
        if not path.is_relative_to(root) or sha(path) != expected:
            raise ValueError("Sealed TRAIN source/input differs")
    source_paths = [*map(Path, report["source_sha256"]),
                    *(root / name for name in _FORMAL_SOURCES),
                    Path(__file__).resolve(),
                    Path(__file__).resolve().parents[1] /
                    "tests/day/test_ppo_paired_advantage_retest_20261014.py",
                    stage / "设计冻结.md", old_output / "gate_report.json",
                    old_output / "summary.json", old_stage / "budget.json",
                    *(old_output / f"gate-{number:03d}.json" for number in range(48))]
    sources = {str(path): sha(path) for path in source_paths}
    output.mkdir(parents=True)
    (output / "gate_report.json").write_bytes(report_bytes)
    atomic_json(stage / "source_gate.json", sources)
    budget.update(elapsed_seconds=max(float(budget.get("elapsed_seconds", 0)),
                                      time.time() - EPOCH), status="gate_passed")
    atomic_json(stage / "budget.json", budget)
    atomic_json(output / "summary.json", {
        "run": RUN, "status": "gate_passed", "complete": False,
        "training_started": False, "training_complete": False,
        "safety_verified": False, "gate_safety_verified": True,
        "formal_data_modified": False, "formal_worker_sessions": 0,
        "pairs_completed": 48, "gate_passed": True,
        "gate_report_sha256": sha(output / "gate_report.json"),
        "validation_days_read": False, "test_days_read": False,
        "inherited_failed_stage": gate.RUN,
    })


def record_full_suite_exit(root, *, session, pid, returncode, log):
    root = Path(root).resolve()
    stage = root / "diagnostics" / RUN
    gate_path = stage / "full_suite_gate.json"
    log = Path(log).resolve()
    if (type(session) is not int or session <= 0 or type(pid) is not int or pid <= 0
            or type(returncode) is not int or returncode != 0
            or not log.is_relative_to(stage) or not log.is_file()
            or gate_path.exists()):
        raise ValueError("Actual successful full-suite session, PID and stage log required")
    budget = _read(stage / "budget.json")
    if budget.get("status") != "gate_passed" or time.time() >= NO_NEW_COMPUTE:
        raise TimeoutError("Full-suite publication missed the five-hour window")
    source_path = stage / "source_gate.json"
    sources = _read(source_path)
    if {name: sha(name) for name in sources} != sources:
        raise ValueError("Source changed during full suite")
    text = log.read_text(encoding="utf-8", errors="replace")
    identity = re.search(r"(?m)^ACTUAL_PID=(\d+)\s*$", text)
    suite = re.search(r"(?m)^(\d{3,}) passed(?:, \d+ skipped)? in [\d.]+s\s*$", text)
    if (identity is None or int(identity.group(1)) != pid
            or "COMMAND=python -m pytest -q\n" not in text
            or suite is None or int(suite.group(1)) < 900
            or " failed" in text or " error" in text):
        raise ValueError("Full-suite output does not show a green suite")
    result = {"actual_exit_verified": True, "session": session, "actual_pid": pid,
              "returncode": 0, "log_sha256": sha(log),
              "source_gate_sha256": sha(source_path),
              "observed_utc": time.time()}
    atomic_json(gate_path, result)
    budget.update(status="full_suite_passed",
                  elapsed_seconds=max(float(budget.get("elapsed_seconds", 0)),
                                      time.time() - EPOCH))
    atomic_json(stage / "budget.json", budget)
    return result


def _verify_full_suite(root):
    stage = Path(root) / "diagnostics" / RUN
    path = stage / "full_suite_gate.json"
    if not path.is_file():
        raise ValueError("Actual exit-verified full suite gate missing")
    result = _read(path)
    log = stage / "full_final.log"
    source_path = stage / "source_gate.json"
    if (result.get("actual_exit_verified") is not True
            or result.get("returncode") != 0
            or type(result.get("session")) is not int or result["session"] <= 0
            or type(result.get("actual_pid")) is not int or result["actual_pid"] <= 0
            or not log.is_file() or sha(log) != result.get("log_sha256")
            or sha(source_path) != result.get("source_gate_sha256")):
        raise ValueError("Actual exit-verified full suite evidence differs")
    sources = _read(source_path)
    if {name: sha(name) for name in sources} != sources:
        raise ValueError("Source changed after full suite")
    return result


def run_worker(root):
    root = Path(root).resolve()
    _verify_full_suite(root)
    can_start_formal(time.time())
    stage = root / "diagnostics" / RUN
    output = root / "results" / RUN
    budget = _read(stage / "budget.json")
    summary = _read(output / "summary.json")
    if (budget.get("status") != "full_suite_passed"
            or budget.get("formal_worker_sessions") != 0
            or summary.get("status") != "gate_passed"
            or summary.get("training_started") is not False
            or summary.get("complete") is not False):
        raise FileExistsError("New formal A/B already attempted or stage changed")
    try:
        with fresh_scope():
            return prior.worker(root)
    finally:
        if (stage / "budget.json").exists():
            row = _read(stage / "budget.json")
            row.update(limit_seconds=18000, formal_worker_sessions=1,
                       elapsed_seconds=max(float(row.get("elapsed_seconds", 0)),
                                           time.time() - EPOCH) + 5)
            atomic_json(stage / "budget.json", row)


def finish(root, *, observed_session, observed_pid, observed_returncode):
    if (type(observed_session) is not int or observed_session <= 0
            or type(observed_pid) is not int or observed_pid <= 0
            or type(observed_returncode) is not int):
        raise ValueError("Root must observe the matching actual worker exit")
    root = Path(root).resolve()
    _verify_full_suite(root)
    stage = root / "diagnostics" / RUN
    output = root / "results" / RUN
    budget = _read(stage / "budget.json")
    if (budget.get("limit_seconds") != 18000
            or budget.get("formal_worker_sessions") != 1
            or budget.get("session_start_utc") is not None
            or budget.get("sessions") != 1):
        raise ValueError("One closed actual worker session required")
    with fresh_scope():
        result = prior.finalize(root, observed_session=observed_session,
                                observed_pid=observed_pid,
                                observed_returncode=observed_returncode)
        try:
            budget = _read(stage / "budget.json")
            elapsed = max(float(budget["elapsed_seconds"]), time.time() - EPOCH) + 5
            if elapsed >= 18000 or time.time() + 5 >= DEADLINE:
                raise TimeoutError("Five-hour closure overrun")
            budget.update(limit_seconds=18000, formal_worker_sessions=1,
                          elapsed_seconds=elapsed)
            atomic_json(stage / "budget.json", budget)
            summary = _read(output / "summary.json")
            summary["elapsed_seconds"] = elapsed
            atomic_json(output / "summary.json", summary)
            if time.time() - EPOCH + 5 > elapsed or time.time() >= DEADLINE:
                raise TimeoutError("Five-hour publication overran reserved tail")
        except BaseException as error:
            prior._fail_closed(output, stage, error)
            raise
    return result


@contextmanager
def fresh_scope():
    values = {"RUN": RUN, "EPOCH": EPOCH, "DEADLINE": DEADLINE,
              "NO_NEW_COMPUTE": NO_NEW_COMPUTE}
    previous_prior = {name: getattr(prior, name) for name in values}
    previous_gate = {name: getattr(gate, name) for name in values}
    try:
        for name, value in values.items():
            setattr(prior, name, value)
            setattr(gate, name, value)
        yield
    finally:
        for name, value in previous_prior.items():
            setattr(prior, name, value)
        for name, value in previous_gate.items():
            setattr(gate, name, value)
