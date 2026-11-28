"""TRAIN-only four-alternative first-decision PPO signal.

No optimizer, evaluation, or formal launcher lives in this module. Prior
experiment files are imported read-only; this independent stage changes
only the number of counterfactual first-action branches.
"""

import math
import json
import os
from pathlib import Path
import secrets
import time

import numpy as np
import torch

from experiments import ppo_paired_advantage_20261013 as prior
from experiments.critic_probe.trajectory import REWARD_SCALE
from experiments.critic_probe.runner import atomic_json
from experiments.critic_probe.trajectory import sha
from experiments.ppo_first_multi_alt_offline_loader_20261017 import (
    authenticate_sealed_parent, load_sealed_bc4)
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template
from vehicle_task_rl.synthetic.day_audit import load_day_instances


RUN = "ppo_first_multi_alt_20261017"
EPOCH = 1792180226
DEADLINE = 1792209026
NO_NEW_COMPUTE = 1792207826
SEED = 17101701
PARENT_SHA = "4f97e83239c3b13a4075bfa3c6c9b6e92fff3e97029ada83d998ad27757efeb3"
ALTERNATIVES = 4
SCREEN_RUN = "ppo_first_multi_alt_offline_screen_20261021"
SCREEN_EPOCH = 1792517180
SCREEN_DEADLINE = 1792531580
SCREEN_NO_NEW_COMPUTE = 1792530380


def draw_first_bundle(logits: torch.Tensor, seed: int) -> tuple[int, tuple[int, ...]]:
    if (logits.ndim != 1 or not logits.numel()
            or not bool(torch.isfinite(logits).all())):
        raise ValueError("Finite nonempty first-action logits required")
    probabilities = torch.softmax(logits.detach(), dim=0)
    indices = torch.multinomial(probabilities, ALTERNATIVES + 1,
                                replacement=True,
                                generator=prior._generator(logits.device, seed))
    return int(indices[0].item()), tuple(int(x.item()) for x in indices[1:])


def mean_alternative_advantage(original: float, alternatives: tuple[float, ...]) -> float:
    values = (original, *alternatives)
    if (len(alternatives) != ALTERNATIVES
            or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
                   for x in values)):
        raise ValueError("Four finite nonnegative branch tardiness values required")
    return (sum(alternatives) / ALTERNATIVES - original) / REWARD_SCALE


def multi_alt_rollout(model, day, schema, *, seed: int, buffer=None,
                      should_stop=lambda: False) -> dict:
    if day.split != DatasetSplit.TRAIN or not day.instance_id.startswith("train-"):
        raise ValueError("Four-alternative signal is TRAIN-only")
    training_mode = model.training
    model.eval()
    try:
        env = prior._env()
        observation = env.reset(day)
        template = build_state_graph_template(day, schema)
        graph = build_state_graph(day, observation, schema, 5, template=template,
                                  action_time_features=True)
        if not np.array_equal(graph.action_pairs, env.feasible_actions()):
            raise ValueError("Initial unguarded action support/order changed")
        with torch.no_grad():
            logits, value = model(graph.to(next(model.parameters()).device))
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError("Nonfinite initial value")
        first, alternatives = draw_first_bundle(logits.reshape(-1), seed)
        original = prior._branch(model, day, schema, template, first, seed + 1,
                                 buffer, should_stop)
        other = [prior._branch(model, day, schema, template, choice, seed + 1,
                               None, should_stop) for choice in alternatives]
        sampled_first = [int(x) for x in graph.action_pairs[first]]
        sampled_others = [[int(x) for x in graph.action_pairs[choice]]
                          for choice in alternatives]
        if (original["actions"][0] != sampled_first
                or [row["actions"][0] for row in other] != sampled_others):
            raise ValueError("Sampled first-action identities differ from completed branches")
        signal = mean_alternative_advantage(
            original["total_tardiness"],
            tuple(row["total_tardiness"] for row in other))
        return {
            "instance_id": day.instance_id, "scale": day.n_tasks,
            "complete": True, "original_complete": original["complete"],
            "alternative_complete": [row["complete"] for row in other],
            "original_action": original["actions"][0],
            "alternative_actions": [row["actions"][0] for row in other],
            "original_actions": original["actions"],
            "alternative_full_actions": [row["actions"] for row in other],
            "sampled_first_pair": sampled_first,
            "sampled_alternative_pairs": sampled_others,
            "original_tardiness": original["total_tardiness"],
            "alternative_tardinesses": [row["total_tardiness"] for row in other],
            "original_makespan": original["makespan"],
            "alternative_makespans": [row["makespan"] for row in other],
            "filtered_candidates": original["filtered_candidates"]
                                   + sum(row["filtered_candidates"] for row in other),
            "raw_advantage": signal,
        }
    finally:
        model.train(training_mode)


def screen_gate(rows: list[dict]) -> dict:
    if type(rows) is not list or len(rows) != 48:
        raise ValueError("Exactly 48 fixed TRAIN screen rows required")
    expected = {(f"train-{scale}-{index:03d}", scale, replicate)
                for scale in (60, 80, 100) for index in range(4)
                for replicate in range(4)}
    seen, informative = set(), []
    def valid_actions(actions, scale):
        return (type(actions) is list and len(actions) == scale
                and all(type(pair) is list and len(pair) == 2
                        and all(type(value) is int and value >= 0 for value in pair)
                        for pair in actions)
                and sorted(pair[1] for pair in actions) == list(range(scale)))

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Complete TRAIN row required")
        if (type(row.get("instance_id")) is not str
                or type(row.get("scale")) is not int
                or type(row.get("replicate")) is not int):
            raise ValueError("Exact TRAIN day and replicate types required")
        key = (row.get("instance_id"), row.get("scale"), row.get("replicate"))
        if key not in expected or key in seen:
            raise ValueError("Foreign or duplicate TRAIN screen identity")
        seen.add(key)
        day_index = (60, 80, 100).index(row["scale"]) * 4 + int(row["instance_id"][-3:])
        expected_seed = SEED * 100 + 4 * day_index + row["replicate"]
        if type(row.get("seed")) is not int or row["seed"] != expected_seed:
            raise ValueError("TRAIN replicate seed differs from frozen independent draw")
        if (row.get("complete") is not True
                or row.get("original_complete") is not True
                or row.get("alternative_complete") != [True] * ALTERNATIVES
                or row.get("filtered_candidates") != 0):
            raise ValueError("Incomplete or ECT-filtered branch")
        alternatives = row.get("alternative_tardinesses")
        makespans = row.get("alternative_makespans")
        action_paths = row.get("alternative_full_actions")
        first_alternatives = row.get("alternative_actions")
        sampled_alternatives = row.get("sampled_alternative_pairs")
        if (type(alternatives) is not list or len(alternatives) != ALTERNATIVES
                or type(makespans) is not list or len(makespans) != ALTERNATIVES
                or type(action_paths) is not list or len(action_paths) != ALTERNATIVES
                or type(first_alternatives) is not list or len(first_alternatives) != ALTERNATIVES
                or type(sampled_alternatives) is not list
                or len(sampled_alternatives) != ALTERNATIVES
                or not valid_actions(row.get("original_actions"), row["scale"])
                or any(not valid_actions(path, row["scale"]) for path in action_paths)
                or row.get("original_action") != row["original_actions"][0]
                or row.get("sampled_first_pair") != row["original_action"]
                or any(first_alternatives[i] != action_paths[i][0]
                       or sampled_alternatives[i] != first_alternatives[i]
                       for i in range(ALTERNATIVES))):
            raise ValueError("Exactly four complete alternatives required")
        signal = mean_alternative_advantage(row.get("original_tardiness"),
                                            tuple(alternatives))
        all_makespans = (row.get("original_makespan"), *makespans)
        if (any(type(value) not in (int, float) or not math.isfinite(value)
                or value < 0 or value > 720 for value in all_makespans)
                or type(row.get("raw_advantage")) not in (int, float)
                or not math.isfinite(row["raw_advantage"])
                or not math.isclose(row["raw_advantage"], signal, abs_tol=1e-9)):
            raise ValueError("Nonfinite, >720 or inconsistent screen branch")
        if abs(signal) > 1e-8:
            informative.append(row)
    if seen != expected:
        raise ValueError("Incomplete frozen TRAIN screen")
    days = {row["instance_id"] for row in informative}
    scales = {row["scale"] for row in informative}
    return {
        "passed": len(informative) >= 8 and len(days) >= 4 and len(scales) >= 2,
        "rows": 48, "branches": 240,
        "nonzero_mean_rows": len(informative),
        "informative_days": len(days), "informative_scales": len(scales),
        "test_days_read": False, "ect_filter_disabled": True,
    }


def source_paths(root: Path) -> tuple[Path, ...]:
    return tuple(sorted((*(root / "experiments").rglob("*.py"),
                         *(root / "src" / "vehicle_task_rl").rglob("*.py"),
                         *(root / "tests" / "day").rglob("*.py"),
                         root / "docs/superpowers/specs/2026-10-17-ppo-multi-alternative-first-decision-design.md",
                         root / "pyproject.toml", root / "requirements.txt")))


def screen_input_paths(root: Path, config, manifest: dict) -> tuple[Path, ...]:
    """Every consumed input byte, including all 300 TRAIN pickle files."""
    root = Path(root).resolve()
    processed = Path(config.processed_dir).resolve()
    records = manifest["records"]
    train = [row for row in records if row["split"] == "train"]
    expected = {f"train-{scale}-{index:03d}" for scale in (60, 80, 100)
                for index in range(100)}
    if (len(train) != 300 or {row["instance_id"] for row in train} != expected
            or len({row["instance_path"] for row in train}) != 300):
        raise ValueError("Exact 300 frozen TRAIN input identities required")
    instance_paths = tuple(sorted((processed / row["instance_path"]).resolve()
                                  for row in train))
    if any(not path.is_relative_to(processed) for path in instance_paths):
        raise ValueError("TRAIN input path escaped sealed processed directory")
    paths = (root / "configs/train_day_v2.yaml", root / "configs/base.yaml",
             Path(config.improvement["day_data_config"]).resolve(),
             Path(config.checkpoints_dir).resolve() / "best_validation.pt",
             processed / "manifest.json", processed / "normalization.json",
             processed / "audit_after.json", *instance_paths)
    if len(paths) != len(set(paths)) or any(not path.is_relative_to(root) for path in paths):
        raise ValueError("Duplicate or foreign screen input path")
    return paths


def run_gate(root: Path, *, run_name=RUN, epoch=EPOCH, deadline=DEADLINE,
             no_new_compute=NO_NEW_COMPUTE, seed=SEED, owner_nonce=None,
             clock=time.time) -> dict:
    """Attempt the fixed BC4 TRAIN screen exactly once; never reads VAL/TEST."""
    if (run_name != SCREEN_RUN or epoch != SCREEN_EPOCH
            or deadline != SCREEN_DEADLINE
            or no_new_compute != SCREEN_NO_NEW_COMPUTE or seed != SEED):
        raise ValueError("Only the fixed one-attempt screen identity/window is allowed")
    root = Path(root).resolve()
    output = root / "results" / run_name
    if output.exists():
        raise FileExistsError("Four-alternative gate already attempted")
    stage = root / "diagnostics" / run_name
    claim = json.loads((stage / "owner.claim").read_text(encoding="utf-8"))
    identity = json.loads((stage / "owner_identity.json").read_text(encoding="utf-8"))
    budget = json.loads((stage / "budget.json").read_text(encoding="utf-8"))
    if (type(owner_nonce) is not str or not owner_nonce
            or claim != {"pid": os.getpid(), "nonce": owner_nonce}
            or identity.get("actual_pid") != os.getpid()
            or identity.get("nonce") != owner_nonce
            or budget.get("owner_pid") != os.getpid()
            or budget.get("status") != "running"):
        raise ValueError("Only the claimed screen owner may start the gate")
    output.mkdir(parents=True)
    stage.mkdir(parents=True, exist_ok=True)
    started = clock()
    summary = {
        "run": run_name, "status": "gate_running", "complete": False,
        "rows_completed": 0, "training_started": False,
        "validation_days_read": False, "test_days_read": False,
        "epoch": epoch, "deadline": deadline,
    }
    atomic_json(output / "summary.json", summary)
    try:
        if not math.isfinite(started) or started < epoch or started >= no_new_compute:
            raise TimeoutError("Four-alternative stage window exhausted")
        torch.set_num_threads(2)
        config_path = root / "configs/train_day_v2.yaml"
        config_sha = sha(config_path)
        base_path = root / "configs/base.yaml"
        base_sha = sha(base_path)
        config = ExperimentConfig.load(config_path)
        parent_path = config.checkpoints_dir / "best_validation.pt"
        if sha(parent_path) != PARENT_SHA:
            raise ValueError("Frozen BC4 identity differs")
        authenticate_sealed_parent(config, parent_path, PARENT_SHA)
        manifest_path = config.processed_dir / "manifest.json"
        manifest_sha = sha(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = {row["instance_id"]: row for row in manifest["records"]
                   if row["split"] == "train"}
        expected_ids = tuple(f"train-{scale}-{index:03d}"
                             for scale in (60, 80, 100) for index in range(4))
        if any(instance_id not in records for instance_id in expected_ids):
            raise ValueError("Frozen 12 TRAIN identities absent before model inference")
        inputs = screen_input_paths(root, config, manifest)
        sources = source_paths(root)
        input_sha = {str(path): sha(path) for path in inputs}
        source_sha = {str(path): sha(path) for path in sources}
        model, schema, _ = load_sealed_bc4(config, parent_path, PARENT_SHA,
                                            "cuda" if torch.cuda.is_available() else "cpu")
        bank = prior.select_train_panel(load_day_instances(config.processed_dir, "train"))
        if (tuple(day.instance_id for day in bank) != expected_ids
                or tuple(day.n_tasks for day in bank) != tuple(int(x.split("-")[1])
                                                                for x in expected_ids)
                or sha(config_path) != config_sha or sha(base_path) != base_sha
                or sha(manifest_path) != manifest_sha
                or {str(path): sha(path) for path in inputs} != input_sha):
            raise ValueError("Selected TRAIN panel differs from pre-load byte seal")
        atomic_json(stage / "input_gate.json", {
            "hashes": input_sha, "training_ids": [day.instance_id for day in bank],
            "validation_days_read": False, "test_days_read": False,
        })
        atomic_json(stage / "source_gate.json", source_sha)
        rows = []
        for day_index, day in enumerate(bank):
            for replicate in range(4):
                if clock() >= no_new_compute:
                    raise TimeoutError("No new screen branch within final reserve")
                branch_seed = seed * 100 + 4 * day_index + replicate
                row = multi_alt_rollout(
                    model, day, schema, seed=branch_seed,
                    should_stop=lambda: clock() >= no_new_compute)
                row.update(replicate=replicate, seed=branch_seed)
                atomic_json(output / f"gate-{len(rows):03d}.json", row)
                rows.append(row)
                summary["rows_completed"] = len(rows)
                atomic_json(output / "summary.json", summary)
                print(f"gate_row {len(rows)}/48 {day.instance_id} r{replicate}", flush=True)
        report = screen_gate(rows)
        if ({str(path): sha(path) for path in inputs} != input_sha
                or {str(path): sha(path) for path in sources} != source_sha
                or clock() >= no_new_compute):
            raise ValueError("Screen input/source/time seal differs")
        report.update(input_sha256=input_sha, source_sha256=source_sha,
                      gate_rows=48, validation_days_read=False,
                      elapsed_seconds=clock() - epoch, training_started=False)
        atomic_json(output / "gate_report.json", report)
        summary.update(status="gate_passed" if report["passed"] else "gate_failed_no_training",
                       gate_passed=report["passed"],
                       gate_report_sha256=sha(output / "gate_report.json"),
                       safety_verified=True, rows_completed=48)
        atomic_json(output / "summary.json", summary)
        return report
    except BaseException as error:
        summary.update(status="failed_no_comparison", complete=False,
                       gate_passed=False, training_started=False,
                       error=f"{type(error).__name__}: {error}",
                       elapsed_seconds=max(0, clock() - epoch))
        atomic_json(output / "summary.json", summary)
        raise


def run_screen_owned(root: Path, *, clock=time.time) -> int:
    """Own the one independent screen; leave final actual-exit audit to root."""
    root = Path(root).resolve()
    stage = root / "diagnostics" / SCREEN_RUN
    budget_path = stage / "budget.json"
    claim_path = stage / "owner.claim"
    nonce = secrets.token_hex(16)
    claim = {"pid": os.getpid(), "nonce": nonce}
    fd = os.open(claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(claim, stream)
    budget, owned = None, False
    report = None
    try:
        budget = json.loads(budget_path.read_text(encoding="utf-8"))
        started = clock()
        if (budget.get("epoch") != SCREEN_EPOCH
                or budget.get("deadline") != SCREEN_DEADLINE
                or budget.get("limit_seconds") != SCREEN_DEADLINE - SCREEN_EPOCH
                or budget.get("no_new_compute") != SCREEN_NO_NEW_COMPUTE
                or budget.get("status") != "planned"
                or budget.get("sessions") != 0
                or budget.get("session_start_utc") is not None
                or budget.get("owner_pid") is not None
                or (root / "results" / SCREEN_RUN).exists()):
            raise FileExistsError("Screen is not a fresh, frozen single attempt")
        if (not math.isfinite(started)
                or not SCREEN_EPOCH <= started < SCREEN_NO_NEW_COMPUTE - 600):
            raise TimeoutError("Insufficient original screen and closure reserve")
        budget.update(status="running", sessions=1, owner_pid=os.getpid(),
                      session_start_utc=started, elapsed_seconds=started - SCREEN_EPOCH)
        atomic_json(budget_path, budget)
        owned = True
        atomic_json(stage / "owner_identity.json", {"actual_pid": os.getpid(),
                                                      "nonce": nonce,
                                                      "started_utc": started})
        report = run_gate(root, run_name=SCREEN_RUN, epoch=SCREEN_EPOCH,
                          deadline=SCREEN_DEADLINE,
                          no_new_compute=SCREEN_NO_NEW_COMPUTE,
                          seed=SEED, owner_nonce=nonce, clock=clock)
        return 0
    finally:
        if owned:
            closed = clock()
            budget.update(elapsed_seconds=max(float(budget["elapsed_seconds"]),
                                              closed - SCREEN_EPOCH) + 5,
                          session_start_utc=None, owner_pid=None,
                          status=("gate_passed_pending_exit" if report and report["passed"]
                                  else "gate_failed_no_training" if report
                                  else "failed"), complete=False)
            atomic_json(budget_path, budget)
        if json.loads(claim_path.read_text(encoding="utf-8")) != claim:
            raise ValueError("Screen owner claim changed during execution")
        claim_path.unlink()


def finalize_screen(root: Path, *, observed_session: int, observed_pid: int,
                    observed_returncode: int, expected_source_gate_sha256: str,
                    clock=time.time) -> dict:
    """Root-only closure after the caller actually observes the owner exit."""
    root = Path(root).resolve()
    stage = root / "diagnostics" / SCREEN_RUN
    output = root / "results" / SCREEN_RUN
    budget_path, summary_path = stage / "budget.json", output / "summary.json"
    budget = json.loads(budget_path.read_text(encoding="utf-8"))
    if budget.get("complete") is True:
        raise FileExistsError("Screen was already finalized")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        identity = json.loads((stage / "owner_identity.json").read_text(encoding="utf-8"))
        exit_proof = json.loads((stage / "owner_exit.json").read_text(encoding="utf-8"))
        now = clock()
        if (type(observed_session) is not int or observed_session <= 0
                or type(observed_pid) is not int or observed_pid <= 0
                or type(observed_returncode) is not int or observed_returncode != 0
                or identity.get("actual_pid") != observed_pid
                or exit_proof.get("actual_pid") != observed_pid
                or exit_proof.get("session_id") != observed_session
                or exit_proof.get("returncode") != observed_returncode
                or exit_proof.get("nonce") != identity.get("nonce")
                or exit_proof.get("observed_after_wait") is not True
                or not isinstance(identity.get("nonce"), str)
                or not identity["nonce"]
                or budget.get("epoch") != SCREEN_EPOCH
                or budget.get("deadline") != SCREEN_DEADLINE
                or budget.get("limit_seconds") != SCREEN_DEADLINE - SCREEN_EPOCH
                or budget.get("no_new_compute") != SCREEN_NO_NEW_COMPUTE
                or budget.get("sessions") != 1
                or budget.get("owner_pid") is not None
                or budget.get("session_start_utc") is not None
                or budget.get("status") not in
                   ("gate_passed_pending_exit", "gate_failed_no_training")
                or summary.get("run") != SCREEN_RUN
                or summary.get("status") not in
                   ("gate_passed", "gate_failed_no_training")
                or summary.get("complete") is not False
                or summary.get("safety_verified") is not True
                or summary.get("rows_completed") != 48
                or summary.get("training_started") is not False
                or summary.get("validation_days_read") is not False
                or summary.get("test_days_read") is not False
                or not math.isfinite(now)
                or now < SCREEN_EPOCH or now + 60 >= SCREEN_DEADLINE
                or any((output / name).exists() for name in
                       ("run.lock", "run.lock.claim", "formal.claim"))
                or (stage / "owner.claim").exists()
                or (root / "checkpoints" / SCREEN_RUN).exists()):
            raise ValueError("Actual clean screen exit and closed gate required")
        if (type(expected_source_gate_sha256) is not str
                or len(expected_source_gate_sha256) != 64
                or sha(stage / "source_gate.json") != expected_source_gate_sha256):
            raise ValueError("Independent pre-exit source seal differs")
        sources = json.loads((stage / "source_gate.json").read_text(encoding="utf-8"))
        inputs = json.loads((stage / "input_gate.json").read_text(encoding="utf-8"))["hashes"]
        report = json.loads((output / "gate_report.json").read_text(encoding="utf-8"))
        config = ExperimentConfig.load(root / "configs/train_day_v2.yaml")
        authenticate_sealed_parent(config, config.checkpoints_dir / "best_validation.pt",
                                    PARENT_SHA)
        manifest = json.loads((config.processed_dir / "manifest.json").read_text(encoding="utf-8"))
        if (not isinstance(sources, dict) or not sources
                or set(sources) != {str(path) for path in source_paths(root)}
                or not isinstance(inputs, dict) or not inputs
                or set(inputs) != {str(path) for path in screen_input_paths(root, config, manifest)}
                or any(not Path(path).resolve().is_relative_to(root)
                       or sha(Path(path)) != digest for path, digest in
                       [*sources.items(), *inputs.items()])
                or report.get("source_sha256") != sources
                or report.get("input_sha256") != inputs
                or sha(output / "gate_report.json") != summary.get("gate_report_sha256")
                or report.get("gate_rows") != 48
                or report.get("validation_days_read") is not False
                or report.get("training_started") is not False):
            raise ValueError("Frozen screen source/input/report identity differs")
        paths = sorted(output.glob("gate-*.json"))
        if len(paths) != 48:
            raise ValueError("Exactly 48 complete screen row files required")
        rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        result = screen_gate(rows)
        if (any(report.get(key) != value for key, value in result.items())
                or summary.get("gate_passed") is not result["passed"]
                or (budget["status"], summary["status"]) !=
                   (("gate_passed_pending_exit", "gate_passed") if result["passed"]
                    else ("gate_failed_no_training", "gate_failed_no_training"))):
            raise ValueError("Published screen differs from complete branch evidence")
        recorded = float(budget.get("elapsed_seconds"))
        elapsed = max(recorded, now - SCREEN_EPOCH) + 60
        if not math.isfinite(elapsed) or elapsed >= SCREEN_DEADLINE - SCREEN_EPOCH:
            raise TimeoutError("Continuous screen closure budget exhausted")
        budget.update(elapsed_seconds=elapsed, complete=True,
                      status="complete_gate_pass" if result["passed"]
                             else "complete_gate_fail")
        atomic_json(budget_path, budget)
        summary.update(complete=True, safety_verified=True, owner_exit_verified=True,
                       formal_training_started=False, observed_session=observed_session,
                       status=budget["status"], elapsed_seconds=elapsed)
        atomic_json(summary_path, summary)
        if clock() - SCREEN_EPOCH > elapsed or clock() >= SCREEN_DEADLINE:
            raise TimeoutError("Root screen closure overran reserved tail")
        return {"complete": True, "screen_passed": result["passed"]}
    except BaseException as error:
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary.pop("aggregate", None)
            summary.update(status="failed_no_comparison", complete=False,
                           safety_verified=False, owner_exit_verified=False,
                           gate_passed=False, gate_report_authoritative=False,
                           error=f"{type(error).__name__}: {error}")
            atomic_json(summary_path, summary)
        raw_report = output / "gate_report.json"
        quarantine = output / "gate_report.unverified.json"
        if raw_report.exists() and not quarantine.exists():
            raw_report.rename(quarantine)
        closed = clock()
        if math.isfinite(closed):
            try:
                recorded = float(budget.get("elapsed_seconds", 0))
            except (TypeError, ValueError, OverflowError):
                recorded = 0
            budget["elapsed_seconds"] = max(recorded if math.isfinite(recorded) else 0,
                                              closed - SCREEN_EPOCH) + 5
        budget.update(status="failed", complete=False)
        atomic_json(budget_path, budget)
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("screen",))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    raise SystemExit(run_screen_owned(args.root))
