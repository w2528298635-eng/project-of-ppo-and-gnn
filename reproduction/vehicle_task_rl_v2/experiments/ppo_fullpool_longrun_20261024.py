"""One-use full-TRAIN PPO runtime with actual-owner-exit publication."""

from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import secrets
import time

import numpy as np
import torch

from experiments import ppo_fullpool_longrun_core_20261023 as core
from experiments import ppo_first_multi_alt_ab_20261021 as old_inputs
from experiments import ppo_multistate_credit_ab_20261023 as old_runtime
from experiments.critic_probe.runner import atomic_json, load_probe_checkpoint, save_probe_checkpoint
from experiments.critic_probe.trajectory import sha
from experiments.ppo_first_multi_alt_offline_loader_20261017 import (
    authenticate_sealed_parent, load_sealed_bc4)
from experiments.ppo_multistate_credit_repair_20261023 import (
    CHANGED_CURRENT, MANIFEST_SHA256, MISSING_EXTERNAL, verify_legacy_rows)
from experiments.tiny_overfit_probe_20261006 import file_hashes
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.synthetic.day_audit import load_day_instances
from vehicle_task_rl.training.day_entrypoint import RunLock, process_alive


RUN = "ppo_fullpool_longrun_20261024"
EPOCH = 1792777620
DEADLINE = 1792820820
NO_NEW_COMPUTE = 1792817220
PARENT_SHA = "4f97e83239c3b13a4075bfa3c6c9b6e92fff3e97029ada83d998ad27757efeb3"


def _read(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _hashes(paths) -> dict:
    return {str(path): sha(path) for path in paths}


def source_paths(root: Path) -> tuple[Path, ...]:
    root = Path(root).resolve()
    own = (
        root / "experiments/ppo_fullpool_longrun_core_20261023.py",
        root / "experiments/ppo_fullpool_longrun_20261024.py",
        root / "tests/day/test_ppo_fullpool_longrun_core_20261023.py",
        root / "tests/day/test_ppo_fullpool_longrun_20261024.py",
        root / "docs/superpowers/specs/2026-10-23-ppo-fullpool-longrun-design.md",
        root / "docs/superpowers/specs/2026-10-24-ppo-fullpool-longrun-execution.md",
        root / "docs/superpowers/plans/2026-10-23-ppo-fullpool-longrun.md",
        root / "docs/superpowers/plans/2026-10-24-ppo-fullpool-longrun-execution.md",
        root / "experiments/ppo_multistate_credit_signal_20261023.py",
        root / "experiments/ppo_progress_kernel_20261009.py",
        root / "experiments/ppo_first_multi_alt_offline_loader_20261017.py",
    )
    return tuple(sorted(set((*own, *old_runtime.source_paths(root)))))


def prior_paths(root: Path) -> tuple[Path, ...]:
    root = Path(root).resolve()
    own = set(source_paths(root))
    paths = []
    for name in ("results", "checkpoints", "experiments", "tests", "snapshots"):
        folder = root / name
        if folder.exists():
            paths.extend(path for path in folder.rglob("*") if path.is_file()
                         and not path.is_relative_to(folder / RUN)
                         and not _is_test_bytes(path)
                         and (name in ("results", "checkpoints", "snapshots")
                              or path.suffix == ".py") and path not in own)
    diagnostics = root / "diagnostics"
    if diagnostics.exists():
        for folder in diagnostics.iterdir():
            if folder.is_dir() and folder.name != RUN:
                paths.extend(path for path in folder.iterdir() if path.is_file()
                             and not _is_test_bytes(path)
                             and path.suffix.lower() in (".json", ".md", ".py", ".yaml", ".yml"))
    return tuple(sorted(set(paths)))


def capture_baseline(root: Path) -> dict:
    root = Path(root).resolve()
    return {"source": _hashes(source_paths(root)),
            "protected": capture_protected_nontest(root),
            "prior": file_hashes(prior_paths(root))}


def _is_test_bytes(path) -> bool:
    normalized = str(path).replace("\\", "/").lower()
    return any(marker in normalized for marker in (
        "/instances/test/", "/routing/test-", "/smoke-test-"))


def exclude_test_manifest_rows(rows: list[dict]) -> tuple[list[dict], int]:
    """Keep sealed non-TEST historical bytes, never inspect TEST file contents."""
    kept = [row for row in rows if not _is_test_bytes(row["path"])]
    return kept, len(rows) - len(kept)


def capture_protected_nontest(root: Path) -> dict:
    root = Path(root).resolve()
    base = root / "snapshots/ppo_stage_20261006"
    specs = (
        ("source_after_hashes.json", 154, CHANGED_CURRENT, {}, 0),
        ("protected_inputs_hashes.json", 1321, {}, MISSING_EXTERNAL, 94),
        ("parent_artifact_hashes.json", 21, {}, {}, 0),
    )
    verified = {}
    for name, total, changed, missing, expected_skipped in specs:
        manifest = base / name
        digest = sha(manifest).upper()
        if digest != MANIFEST_SHA256[name]:
            raise ValueError(f"Historical protection manifest changed: {name}")
        rows = _read(manifest)
        if type(rows) is not list or len(rows) != total:
            raise ValueError("Historical protection inventory count changed")
        kept, skipped = exclude_test_manifest_rows(rows)
        if skipped != expected_skipped:
            raise ValueError("Historical TEST exclusion count changed")
        verified[name] = {
            "manifest_sha256": digest, "skipped_test_bytes": skipped,
            **verify_legacy_rows(root, kept, expected_count=len(kept),
                                 changed_current=changed, absent_external=missing),
        }
    return verified


def seed_runtime(seed: int) -> None:
    if type(seed) is not int or seed < 0:
        raise ValueError("Nonnegative integer runtime seed required")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validation_partitions(days) -> tuple[tuple, tuple]:
    by_id = {day.instance_id: day for day in days}
    expected = {f"validation-{scale}-{index:03d}"
                for scale in (60, 80, 100) for index in range(15)}
    if (len(days) != 45 or set(by_id) != expected
            or any(day.split != DatasetSplit.VALIDATION for day in days)):
        raise ValueError("Exactly the 45 frozen validation days required")
    selection = tuple(by_id[f"validation-{scale}-{index:03d}"]
                      for scale in (60, 80, 100) for index in range(5))
    gate = tuple(by_id[f"validation-{scale}-{index:03d}"]
                 for scale in (60, 80, 100) for index in range(5, 15))
    return selection, gate


def fresh_budget(budget: dict, *, now: float, stage_clean: bool) -> bool:
    if (budget.get("epoch") != EPOCH or budget.get("deadline") != DEADLINE
            or budget.get("no_new_compute") != NO_NEW_COMPUTE
            or budget.get("limit_seconds") != DEADLINE - EPOCH
            or budget.get("status") != "planned" or budget.get("sessions") != 0
            or budget.get("owner_pid") is not None
            or budget.get("session_start_utc") is not None
            or type(budget.get("elapsed_seconds")) not in (int, float)
            or not math.isfinite(budget["elapsed_seconds"])
            or budget["elapsed_seconds"] < 0 or not stage_clean):
        raise FileExistsError("A fresh one-use full-pool stage is required")
    if not math.isfinite(now) or now < EPOCH or now + 1200 >= NO_NEW_COMPUTE:
        raise TimeoutError("Insufficient original window for new computation")
    return True


def prepare_inputs(root: Path, device: str) -> dict:
    root = Path(root).resolve()
    config = ExperimentConfig.load(root / "configs/train_day_v2.yaml")
    parent_path = Path(config.checkpoints_dir) / "best_validation.pt"
    authenticate_sealed_parent(config, parent_path, PARENT_SHA)
    manifest = _read(Path(config.processed_dir) / "manifest.json")
    paths = old_inputs.formal_input_paths(root, config, manifest)
    hashes = _hashes(paths)
    if len(hashes) != 352 or any("test-" in Path(path).name.lower() for path in hashes):
        raise ValueError("TRAIN300/VAL45-only input seal required")
    parent, schema, approval = load_sealed_bc4(config, parent_path, PARENT_SHA, device)
    train = tuple(sorted(load_day_instances(config.processed_dir, "train"),
                         key=lambda day: (day.n_tasks, day.instance_id)))
    val = tuple(sorted(load_day_instances(config.processed_dir, "validation"),
                       key=lambda day: (day.n_tasks, day.instance_id)))
    select, gate = validation_partitions(val)
    train_ids = [f"train-{scale}-{index:03d}"
                 for scale in (60, 80, 100) for index in range(100)]
    if (len(train) != 300 or [day.instance_id for day in train] != train_ids
            or _hashes(paths) != hashes or len(core.schedule(core.SEED)) != 1600):
        raise ValueError("Frozen complete TRAIN300 input set changed during load")
    weights = parent.state_dict()
    if len(weights) != 66 or any(not bool(torch.isfinite(tensor).all())
                                  for tensor in weights.values()):
        raise ValueError("Authenticated BC4 must contain 66 finite tensors")
    return {"parent": parent, "schema": schema, "training": train,
            "validation": val, "selection": select, "gate": gate,
            "input_hashes": hashes, "approval": approval}


def verify_update_chain(output: Path, plan: tuple[int, ...]) -> str:
    folder = Path(output) / "updates"
    paths = sorted(folder.glob("update-*.json"))
    if len(paths) != 100 or [path.name for path in paths] != [
            f"update-{number:04d}.json" for number in range(1, 101)]:
        raise ValueError("Exactly 100 atomic update receipts required")
    counts = Counter()
    previous = "0" * 64
    for number, path in enumerate(paths, 1):
        row = _read(path)
        indices = list(plan[(number - 1) * 16:number * 16])
        counts.update(indices)
        optimization = row.get("optimization")
        if (row.get("update") != number or row.get("indices") != indices
                or row.get("counts") != [counts[i] for i in range(300)]
                or row.get("previous_sha256") != previous
                or row.get("complete_episodes") != 16
                or type(row.get("transitions")) is not int or row["transitions"] <= 0
                or type(optimization) is not dict
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in optimization.values())
                or optimization.get("optimized_transitions", 0) <= 0
                or not 0 < optimization.get("optimization_coverage", 0) <= 1):
            raise ValueError(f"Invalid complete update receipt {number}")
        previous = sha(path)
    if Counter(counts.values()) != Counter({5: 200, 6: 100}):
        raise ValueError("Full-pool exposure counts differ")
    return previous


def validate_original_rows(rows: list[dict], expected_ids: list[str],
                           expected_tasks: list[int]) -> bool:
    if len(rows) != len(expected_ids) or len(expected_ids) != len(expected_tasks):
        raise ValueError("Complete original-day row count required")
    for row, expected_id, n_tasks in zip(rows, expected_ids, expected_tasks):
        actions = row.get("actions")
        if (row.get("instance_id") != expected_id or row.get("complete") is not True
                or row.get("filtered_candidates") != 0
                or type(row.get("makespan")) not in (int, float)
                or not math.isfinite(row["makespan"])
                or row["makespan"] > 720 + 1e-8
                or type(row.get("total_tardiness")) not in (int, float)
                or not math.isfinite(row["total_tardiness"])
                or row["total_tardiness"] < 0
                or type(actions) is not list or len(actions) != n_tasks
                or any(type(pair) not in (list, tuple) or len(pair) != 2
                       or type(pair[0]) is not int or type(pair[1]) is not int
                       for pair in actions)
                or sorted(pair[1] for pair in actions) != list(range(n_tasks))):
            raise ValueError(f"Incomplete, filtered or over720 original day: {expected_id}")
    return True


def _finite66(weights: dict) -> bool:
    return (isinstance(weights, dict) and len(weights) == 66
            and all(isinstance(tensor, torch.Tensor)
                    and bool(torch.isfinite(tensor).all())
                    for tensor in weights.values()))


def save_milestone(directory: Path, *, update: int, model_state: dict,
                   optimizer_state: dict, exposure: list[int]) -> str:
    if (update not in core.CHECKPOINT_UPDATES or type(update) is not int
            or not _finite66(model_state)
            or type(exposure) is not list or len(exposure) != 300
            or any(type(count) is not int or count < 0 or count > 6 for count in exposure)
            or type(optimizer_state) is not dict):
        raise ValueError("Finite 66-tensor frozen milestone required")
    pointer = Path(directory) / f"milestone-{update:04d}" / "latest.pt"
    if pointer.exists() or pointer.parent.exists():
        raise FileExistsError("Milestone generation already exists")
    state = {"run": RUN, "update": update,
             "model_state": {name: tensor.detach().cpu().clone()
                             for name, tensor in model_state.items()},
             "optimizer_state": optimizer_state, "exposure": exposure,
             "torch_rng_state": torch.random.get_rng_state(),
             "cuda_rng_state": torch.cuda.get_rng_state_all()
             if torch.cuda.is_available() else [],
             "numpy_rng_state": np.random.get_state()}
    return save_probe_checkpoint(pointer, state)


def verify_milestone(directory: Path, *, update: int,
                     expected_pointer_sha256: str) -> dict:
    pointer = Path(directory) / f"milestone-{update:04d}" / "latest.pt"
    if (type(update) is not int or update not in core.CHECKPOINT_UPDATES
            or sha(pointer) != expected_pointer_sha256):
        raise ValueError("Milestone pointer hash differs")
    state = load_probe_checkpoint(pointer)
    if (state.get("run") != RUN or state.get("update") != update
            or not _finite66(state.get("model_state"))
            or type(state.get("optimizer_state")) is not dict
            or type(state.get("exposure")) is not list
            or len(state["exposure"]) != 300
            or any(type(value) is not int or value < 0 or value > 6
                   for value in state["exposure"])
            or type(state.get("cuda_rng_state")) is not list
            or (torch.cuda.is_available() and not state["cuda_rng_state"])):
        raise ValueError("Milestone generation identity or finite tensors differ")
    return state


def candidate_receipt(update: int, endpoint: dict,
                      pointer_sha256: str) -> dict:
    if (type(update) is not int or update not in core.CHECKPOINT_UPDATES
            or type(pointer_sha256) is not str or len(pointer_sha256) != 64
            or type(endpoint) is not dict
            or set(endpoint) != {"days", "total_tardiness"}):
        raise ValueError("Only one frozen selection15 endpoint allowed")
    rows = endpoint["days"]
    ids = [f"validation-{scale}-{index:03d}"
           for scale in (60, 80, 100) for index in range(5)]
    if type(rows) is not list or len(rows) != 15:
        raise ValueError("Exactly the selection15 required")
    for row, expected in zip(rows, ids):
        n_tasks = int(expected.split("-")[1])
        actions = row.get("actions")
        if (row.get("instance_id") != expected or row.get("complete") is not True
                or row.get("blocked_candidate_count") != 0
                or type(row.get("makespan")) not in (int, float)
                or not math.isfinite(row["makespan"])
                or row["makespan"] > 720 + 1e-8
                or type(row.get("total_tardiness")) not in (int, float)
                or not math.isfinite(row["total_tardiness"])
                or row["total_tardiness"] < 0
                or type(actions) is not list or len(actions) != n_tasks
                or sorted(pair[1] for pair in actions) != list(range(n_tasks))):
            raise ValueError("Incomplete or over720 selection day")
    total = endpoint["total_tardiness"]
    if (type(total) not in (int, float) or not math.isfinite(total)
            or not math.isclose(total, sum(row["total_tardiness"] for row in rows),
                                abs_tol=1e-7)):
        raise ValueError("Selection15 total differs from daily certificates")
    return {"update": update, "selection_tardiness": total,
            "checkpoint_pointer_sha256": pointer_sha256, "endpoint": endpoint}


def run_update(arm: dict, training, schema, indices, *, update: int,
               seed: int, should_stop) -> dict:
    if type(update) is not int or not 1 <= update <= 100:
        raise ValueError("Only one of 100 frozen PPO updates allowed")
    buffer, rows = core.collect_complete(
        arm["model"], training, schema, tuple(indices), seed=seed,
        ordinal=(update - 1) * 16, should_stop=should_stop)
    validate_original_rows(rows,
                           [training[index].instance_id for index in indices],
                           [training[index].n_tasks for index in indices])
    if should_stop():
        raise TimeoutError("Before full-pool PPO optimizer update")
    optimization = arm["ppo"].update(buffer)
    if (not optimization or any(type(value) not in (int, float)
                                or not math.isfinite(value)
                                for value in optimization.values())
            or optimization.get("optimized_transitions", 0) <= 0
            or not 0 < optimization.get("optimization_coverage", 0) <= 1
            or optimization.get("full_buffer_diagnostics_complete") != 1
            or not _finite66(arm["model"].state_dict())):
        raise ValueError("Incomplete or nonfinite original PPO optimizer update")
    return {"update": update, "complete_episodes": len(indices),
            "transitions": len(buffer), "rows": rows,
            "optimization": optimization}


def screen_from_endpoints(update: int, endpoints: dict) -> dict:
    """Align split metrics by frozen IDs before applying the one-seed gate."""
    if type(endpoints) is not dict or set(endpoints) != {"baseline", "selected"}:
        raise ValueError("Only baseline and selected TRAIN/VAL endpoints allowed")
    expected = {
        "train30": [f"train-{scale}-{index:03d}"
                    for scale in (60, 80, 100) for index in range(10)],
        "selection15": [f"validation-{scale}-{index:03d}"
                        for scale in (60, 80, 100) for index in range(5)],
        "gate30": [f"validation-{scale}-{index:03d}"
                   for scale in (60, 80, 100) for index in range(5, 15)],
    }
    aligned = {}
    for arm in ("baseline", "selected"):
        if type(endpoints[arm]) is not dict or set(endpoints[arm]) != set(expected):
            raise ValueError("TRAIN30, selection15 and gate30 required")
        aligned[arm] = {}
        for split, ids in expected.items():
            endpoint = endpoints[arm][split]
            if type(endpoint) is not dict or set(endpoint) != {"days", "total_tardiness"}:
                raise ValueError("Exact original endpoint fields required")
            rows = endpoint["days"]
            if (type(rows) is not list or [row.get("instance_id") for row in rows] != ids
                    or any(type(row.get("total_tardiness")) not in (int, float)
                           or not math.isfinite(row["total_tardiness"])
                           or row["total_tardiness"] < 0 for row in rows)
                    or type(endpoint["total_tardiness"]) not in (int, float)
                    or not math.isclose(endpoint["total_tardiness"],
                                        sum(row["total_tardiness"] for row in rows),
                                        abs_tol=1e-7)):
                raise ValueError("Missing or reordered frozen endpoint day")
            for row, identity in zip(rows, ids):
                n_tasks = int(identity.split("-")[1])
                actions = row.get("actions")
                if (row.get("complete") is not True
                        or row.get("blocked_candidate_count") != 0
                        or type(row.get("makespan")) not in (int, float)
                        or not math.isfinite(row["makespan"])
                        or not 0 <= row["makespan"] <= 720 + 1e-8
                        or type(actions) is not list or len(actions) != n_tasks
                        or sorted(pair[1] for pair in actions) != list(range(n_tasks))):
                    raise ValueError("Incomplete, filtered or over720 greedy endpoint")
            aligned[arm][split] = [row["total_tardiness"] for row in rows]
        aligned[arm]["validation45"] = (
            aligned[arm]["selection15"] + aligned[arm]["gate30"])
    return core.screen({"update": update, **aligned["selected"]}, aligned["baseline"])


def publication_gate(summary: dict, budget: dict, owner_exit: dict, *,
                     observed_session: int, observed_pid: int,
                     observed_returncode: int, expected_nonce: str,
                     locks_clear: bool, owner_process_alive: bool,
                     now: float) -> bool:
    if (type(observed_session) is not int or observed_session <= 0
            or type(observed_pid) is not int or observed_pid <= 0
            or type(observed_returncode) is not int or observed_returncode != 0
            or owner_exit != {"session_id": observed_session,
                              "actual_pid": observed_pid, "returncode": 0,
                              "nonce": expected_nonce}
            or locks_clear is not True or owner_process_alive is not False):
        raise ValueError("Actual matching owner exit0, nonce and cleared locks required")
    if (summary.get("status") != "verified_pending_owner_exit"
            or summary.get("complete") is not False
            or summary.get("training_complete") is not True
            or summary.get("safety_verified") is not True
            or summary.get("formal_data_modified") is not False
            or summary.get("updates_completed") != 100
            or summary.get("test_days_read") is not False
            or budget.get("epoch") != EPOCH or budget.get("deadline") != DEADLINE
            or budget.get("status") != "pending_owner_exit"
            or budget.get("sessions") != 1 or budget.get("owner_pid") is not None
            or budget.get("session_start_utc") is not None):
        raise ValueError("Incomplete or active full-pool stage cannot publish")
    elapsed = budget.get("elapsed_seconds")
    if (type(elapsed) not in (int, float) or not math.isfinite(elapsed)
            or elapsed < 0 or elapsed >= DEADLINE - EPOCH
            or not math.isfinite(now) or now < EPOCH or now + 1200 >= DEADLINE):
        raise TimeoutError("Original continuous publication window exhausted")
    return True


def commit_publication(stage: Path, output: Path, aggregate: dict, *,
                       elapsed: float, before_summary=None) -> dict:
    """Close budget before writing the only affirmative summary, last."""
    stage, output = Path(stage), Path(output)
    budget, summary = _read(stage / "budget.json"), _read(output / "summary.json")
    if (budget.get("status") != "pending_owner_exit"
            or summary.get("status") != "verified_pending_owner_exit"
            or summary.get("complete") is not False
            or "aggregate" in summary):
        raise ValueError("Only pending negative-safe state can publish")
    budget.update(status="complete", complete=True, elapsed_seconds=float(elapsed))
    atomic_json(stage / "budget.json", budget)
    if before_summary is not None:
        before_summary()
    summary.update(status="complete", complete=True,
                   owner_exit_verified=True, coordinator_exit_verified=True,
                   aggregate=aggregate, elapsed_seconds=float(elapsed))
    atomic_json(output / "summary.json", summary)
    return {"complete": True, "elapsed_seconds": elapsed,
            "one_seed_screen_passed": aggregate.get("passed") is True}


def _run_formal(root: Path, *, nonce: str, clock=time.time) -> None:
    root = Path(root).resolve()
    stage = root / "diagnostics" / RUN
    output = root / "results" / RUN
    checkpoints = root / "checkpoints" / RUN
    identity = _read(stage / "owner_identity.json")
    if (identity.get("actual_pid") != os.getpid() or identity.get("nonce") != nonce
            or _read(stage / "owner.claim") != {"actual_pid": os.getpid(), "nonce": nonce}
            or checkpoints.exists()):
        raise ValueError("Only the fresh claimed actual owner may train")
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen full-pool stage requires existing CUDA")
    torch.set_num_threads(2)
    stop = lambda: clock() >= NO_NEW_COMPUTE
    if stop():
        raise TimeoutError("No-new-compute cutoff reached before formal work")
    baseline = capture_baseline(root)
    snapshots = stage / "snapshots"
    for name, value in baseline.items():
        atomic_json(snapshots / f"{name}_before.json", value)
    prepared = prepare_inputs(root, "cuda")
    input_hashes = prepared["input_hashes"]
    if _hashes(map(Path, input_hashes)) != input_hashes or capture_baseline(root) != baseline:
        raise ValueError("Input/source/protected/prior changed before optimizer")
    parent, schema = prepared["parent"], prepared["schema"]
    seed_runtime(core.SEED)
    training, selection, gate = prepared["training"], prepared["selection"], prepared["gate"]
    train30 = tuple(training[scale * 100 + index]
                    for scale in range(3) for index in range(10))
    plan = core.schedule(core.SEED)
    if (len(plan) != 1600 or Counter(Counter(plan).values()) != Counter({5: 200, 6: 100})
            or len(selection) != 15 or len(gate) != 30):
        raise ValueError("Frozen complete TRAIN300/VAL45 schedule differs")
    protocol = {
        "run": RUN, "seed": core.SEED, "epoch": EPOCH, "deadline": DEADLINE,
        "no_new_compute": NO_NEW_COMPUTE, "parent_sha256": PARENT_SHA,
        "training_ids": [day.instance_id for day in training],
        "selection_ids": [day.instance_id for day in selection],
        "gate_ids": [day.instance_id for day in gate],
        "train_monitor_ids": [day.instance_id for day in train30],
        "schedule": list(plan), "source_sha256": baseline["source"],
        "input_sha256": input_hashes,
        "protected_before_sha256": sha(snapshots / "protected_before.json"),
        "prior_before_sha256": sha(snapshots / "prior_before.json"),
        "updates": 100, "episodes_per_update": 16,
        "gamma": 1., "gae_lambda": 1., "minibatch_order": "progress_balanced",
        "learning_rate": 3e-5, "entropy_coefficient": .01,
        "value_coefficient": .5, "clip_ratio": .2, "max_grad_norm": .5,
        "epochs": 4, "minibatch_size": 32, "sampled_action_kl_stop": .02,
        "selection_updates": list(core.CHECKPOINT_UPDATES),
        "gate_first_evaluated_after_selection_freeze": True,
        "ect_action_filter": False, "search": False, "test_days_read": False,
    }
    atomic_json(output / "protocol.json", protocol)
    atomic_json(stage / "source_gate.json", baseline["source"])
    atomic_json(stage / "input_gate.json", input_hashes)
    parent_weights = {name: tensor.detach().cpu().clone()
                      for name, tensor in parent.state_dict().items()}
    if not _finite66(parent_weights):
        raise ValueError("Frozen BC4 parent tensors invalid")
    with RunLock(output):
        arm = core.make_ppo(parent, schema, stop)
        if (not _finite66(arm["model"].state_dict())
                or any(not torch.equal(tensor.detach().cpu(), parent_weights[name])
                       for name, tensor in arm["model"].state_dict().items())
                or arm["optimizer"].state):
            raise ValueError("PPO did not start from frozen BC4 with fresh Adam")
        summary = _read(output / "summary.json")
        summary.update(status="training", training_started=True,
                       actual_pid=os.getpid(), nonce=nonce)
        atomic_json(output / "summary.json", summary)
        counts = Counter()
        pointer_hashes = {}
        candidates = []
        zero_pointer = save_milestone(checkpoints, update=0,
                                      model_state=arm["model"].state_dict(),
                                      optimizer_state=arm["optimizer"].state_dict(),
                                      exposure=[0] * 300)
        pointer_hashes["0"] = zero_pointer
        zero_endpoint = core.evaluate(arm["model"], selection, schema, stop)
        zero_candidate = candidate_receipt(0, zero_endpoint, zero_pointer)
        atomic_json(output / "candidate-0000.json", zero_candidate)
        candidates.append(zero_candidate)
        previous = "0" * 64
        for update in range(1, 101):
            if stop():
                raise TimeoutError("Before complete original PPO update")
            indices = plan[(update - 1) * 16:update * 16]
            result = run_update(arm, training, schema, indices, update=update,
                                seed=core.SEED, should_stop=stop)
            if result["complete_episodes"] != 16 or result["transitions"] != sum(
                    training[index].n_tasks for index in indices):
                raise ValueError("Incomplete 16-day on-policy update")
            counts.update(indices)
            update_receipt = {**result, "indices": list(indices),
                              "counts": [counts[index] for index in range(300)],
                              "previous_sha256": previous,
                              "model_finite66": True,
                              "parent_sha256": PARENT_SHA}
            update_path = output / "updates" / f"update-{update:04d}.json"
            atomic_json(update_path, update_receipt)
            previous = sha(update_path)
            atomic_json(output / "update_commit.json", {
                "update": update, "receipt_sha256": previous})
            if update in core.CHECKPOINT_UPDATES:
                pointer = save_milestone(
                    checkpoints, update=update,
                    model_state=arm["model"].state_dict(),
                    optimizer_state=arm["optimizer"].state_dict(),
                    exposure=[counts[index] for index in range(300)])
                pointer_hashes[str(update)] = pointer
                candidate = candidate_receipt(
                    update, core.evaluate(arm["model"], selection, schema, stop),
                    pointer)
                atomic_json(output / f"candidate-{update:04d}.json", candidate)
                candidates.append(candidate)
            summary = _read(output / "summary.json")
            summary["updates_completed"] = update
            atomic_json(output / "summary.json", summary)
            if update % 5 == 0:
                print(f"complete_updates={update}/100", flush=True)
        if (verify_update_chain(output, plan) != previous
                or Counter(counts.values()) != Counter({5: 200, 6: 100})
                or len(candidates) != 6):
            raise ValueError("100-update exposure or checkpoint chain differs")
        chosen_update = core.choose_checkpoint(candidates)
        choice = {"update": chosen_update, "selection_only": True,
                  "candidate_sha256": _hashes(
                      output / f"candidate-{number:04d}.json"
                      for number in core.CHECKPOINT_UPDATES),
                  "gate_evaluated": False}
        atomic_json(output / "selection_choice.json", choice)
        selected_state = verify_milestone(
            checkpoints, update=chosen_update,
            expected_pointer_sha256=pointer_hashes[str(chosen_update)])
        selected_model = core.make_ppo(parent, schema, stop)["model"]
        selected_model.load_state_dict(selected_state["model_state"], strict=True)
        selected_candidate = next(row for row in candidates
                                  if row["update"] == chosen_update)
        # Gate and train monitor are touched only after selection_choice.json commits.
        endpoints = {
            "baseline": {"selection15": zero_endpoint,
                         "gate30": core.evaluate(parent, gate, schema, stop),
                         "train30": core.evaluate(parent, train30, schema, stop)},
            "selected": {"selection15": selected_candidate["endpoint"],
                         "gate30": core.evaluate(selected_model, gate, schema, stop),
                         "train30": core.evaluate(selected_model, train30, schema, stop)}}
        aggregate = screen_from_endpoints(chosen_update, endpoints)
        atomic_json(output / "endpoints.json", endpoints)
        atomic_json(output / "screen_pending.json", aggregate)
        if (_hashes(map(Path, input_hashes)) != input_hashes
                or any(not torch.equal(value, parent.state_dict()[name].detach().cpu())
                       for name, value in parent_weights.items())):
            raise ValueError("Frozen BC4 or TRAIN/VAL inputs changed during training")
        after = capture_baseline(root)
        for name, value in after.items():
            atomic_json(snapshots / f"{name}_after.json", value)
        if after != baseline:
            raise ValueError("Old source/protected/prior identity changed")
        receipt = {
            "run": RUN, "seed": core.SEED, "actual_pid": os.getpid(),
            "nonce": nonce, "updates_completed": 100,
            "update_chain_sha256": previous, "checkpoint_pointer_sha256": pointer_hashes,
            "selection_update": chosen_update,
            "protocol_sha256": sha(output / "protocol.json"),
            "endpoints_sha256": sha(output / "endpoints.json"),
            "selection_choice_sha256": sha(output / "selection_choice.json"),
            "source_gate_sha256": sha(stage / "source_gate.json"),
            "input_gate_sha256": sha(stage / "input_gate.json"),
            "parent_finite66": True, "final_finite66": True,
            "test_days_read": False, "ect_action_filter": False,
        }
        atomic_json(output / "verification_receipt.json", receipt)
    if any((output / name).exists() for name in ("run.lock", "run.lock.claim")):
        raise ValueError("Run lock remained after complete worker")
    summary = _read(output / "summary.json")
    summary.update(status="verified_pending_owner_exit", complete=False,
                   training_complete=True, safety_verified=True,
                   formal_data_modified=False, updates_completed=100,
                   receipt_sha256=sha(output / "verification_receipt.json"),
                   test_days_read=False, ect_action_filter=False)
    atomic_json(output / "summary.json", summary)


def run_owned(root: Path, *, clock=time.time) -> int:
    root = Path(root).resolve()
    stage, output = root / "diagnostics" / RUN, root / "results" / RUN
    budget = _read(stage / "budget.json")
    fresh_budget(budget, now=clock(),
                 stage_clean=(not output.exists()
                              and not (root / "checkpoints" / RUN).exists()
                              and not (stage / "owner.claim").exists()
                              and not (stage / "owner_identity.json").exists()))
    nonce = secrets.token_hex(16)
    claim = {"actual_pid": os.getpid(), "nonce": nonce}
    claim_path = stage / "owner.claim"
    fd = os.open(claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(claim, stream)
    owned, succeeded = False, False
    try:
        now = clock()
        budget.update(status="running", sessions=1, owner_pid=os.getpid(),
                      session_start_utc=now,
                      elapsed_seconds=max(float(budget["elapsed_seconds"]), now - EPOCH))
        atomic_json(stage / "budget.json", budget)
        owned = True
        atomic_json(stage / "owner_identity.json", {**claim, "started_utc": now})
        output.mkdir(parents=True)
        atomic_json(output / "summary.json", {
            "run": RUN, "status": "running", "complete": False,
            "training_complete": False, "safety_verified": False,
            "formal_data_modified": False, "updates_completed": 0,
            "test_days_read": False, "epoch": EPOCH, "deadline": DEADLINE})
        _run_formal(root, nonce=nonce, clock=clock)
        summary = _read(output / "summary.json")
        if (summary.get("status") != "verified_pending_owner_exit"
                or summary.get("training_complete") is not True
                or summary.get("safety_verified") is not True
                or summary.get("updates_completed") != 100
                or summary.get("complete") is not False):
            raise ValueError("Only a complete safe full-pool worker may exit zero")
        succeeded = True
        return 0
    except BaseException as error:
        if owned and (output / "summary.json").exists():
            summary = _read(output / "summary.json")
            summary.pop("aggregate", None)
            summary.update(status="failed_no_comparison", complete=False,
                           training_complete=False, safety_verified=False,
                           error=f"{type(error).__name__}: {error}")
            atomic_json(output / "summary.json", summary)
        raise
    finally:
        if owned:
            closed = clock()
            budget.update(elapsed_seconds=max(float(budget["elapsed_seconds"]),
                                              closed - EPOCH) + 5,
                          session_start_utc=None, owner_pid=None,
                          status="pending_owner_exit" if succeeded else "failed",
                          complete=False)
            atomic_json(stage / "budget.json", budget)
        if claim_path.exists():
            if _read(claim_path) != claim:
                raise ValueError("Owner claim changed during execution")
            claim_path.unlink()


def _verify_evidence(root: Path, summary: dict, budget: dict, *,
                     observed_session: int, observed_pid: int,
                     observed_returncode: int,
                     expected_source_gate_sha256: str, now: float) -> dict:
    root = Path(root).resolve()
    stage, output = root / "diagnostics" / RUN, root / "results" / RUN
    checkpoints = root / "checkpoints" / RUN
    owner = _read(stage / "owner_identity.json")
    locks_clear = not any(path.exists() for path in (
        stage / "owner.claim", output / "run.lock", output / "run.lock.claim"))
    publication_gate(summary, budget, _read(stage / "owner_exit.json"),
                     observed_session=observed_session,
                     observed_pid=observed_pid,
                     observed_returncode=observed_returncode,
                     expected_nonce=owner["nonce"], locks_clear=locks_clear,
                     owner_process_alive=process_alive(observed_pid), now=now)
    receipt = _read(output / "verification_receipt.json")
    if (owner.get("actual_pid") != observed_pid
            or summary.get("actual_pid") != observed_pid
            or summary.get("nonce") != owner["nonce"]
            or receipt.get("actual_pid") != observed_pid
            or receipt.get("nonce") != owner["nonce"]
            or receipt.get("run") != RUN or receipt.get("seed") != core.SEED
            or receipt.get("updates_completed") != 100
            or receipt.get("parent_finite66") is not True
            or receipt.get("final_finite66") is not True
            or receipt.get("test_days_read") is not False
            or receipt.get("ect_action_filter") is not False
            or sha(output / "verification_receipt.json") != summary.get("receipt_sha256")):
        raise ValueError("Actual owner or 100-update verification receipt differs")
    baseline = {name: _read(stage / "snapshots" / f"{name}_before.json")
                for name in ("source", "protected", "prior")}
    after = {name: _read(stage / "snapshots" / f"{name}_after.json")
             for name in ("source", "protected", "prior")}
    if (baseline != after or capture_baseline(root) != baseline
            or baseline["source"] != _read(stage / "source_gate.json")
            or expected_source_gate_sha256 != sha(stage / "source_gate.json")
            or receipt.get("source_gate_sha256") != expected_source_gate_sha256):
        raise ValueError("Source/protected/prior before-after identity changed")
    input_gate = _read(stage / "input_gate.json")
    config = ExperimentConfig.load(root / "configs/train_day_v2.yaml")
    manifest = _read(Path(config.processed_dir) / "manifest.json")
    expected_inputs = old_inputs.formal_input_paths(root, config, manifest)
    if (len(input_gate) != 352 or set(input_gate) != set(map(str, expected_inputs))
            or _hashes(map(Path, input_gate)) != input_gate
            or receipt.get("input_gate_sha256") != sha(stage / "input_gate.json")):
        raise ValueError("Authenticated TRAIN300/VAL45 input seal differs")
    payload, _, _ = authenticate_sealed_parent(
        config, Path(config.checkpoints_dir) / "best_validation.pt", PARENT_SHA)
    if not _finite66(payload["model_state"]):
        raise ValueError("Frozen BC4 parent tensors differ")
    protocol = _read(output / "protocol.json")
    plan = core.schedule(core.SEED)
    train_ids = [f"train-{scale}-{index:03d}"
                 for scale in (60, 80, 100) for index in range(100)]
    selection_ids = [f"validation-{scale}-{index:03d}"
                     for scale in (60, 80, 100) for index in range(5)]
    gate_ids = [f"validation-{scale}-{index:03d}"
                for scale in (60, 80, 100) for index in range(5, 15)]
    if (sha(output / "protocol.json") != receipt.get("protocol_sha256")
            or protocol.get("run") != RUN or protocol.get("seed") != core.SEED
            or protocol.get("epoch") != EPOCH or protocol.get("deadline") != DEADLINE
            or protocol.get("no_new_compute") != NO_NEW_COMPUTE
            or protocol.get("parent_sha256") != PARENT_SHA
            or protocol.get("training_ids") != train_ids
            or protocol.get("selection_ids") != selection_ids
            or protocol.get("gate_ids") != gate_ids
            or protocol.get("schedule") != list(plan)
            or protocol.get("source_sha256") != baseline["source"]
            or protocol.get("input_sha256") != input_gate
            or protocol.get("ect_action_filter") is not False
            or protocol.get("search") is not False
            or protocol.get("test_days_read") is not False
            or protocol.get("gate_first_evaluated_after_selection_freeze") is not True):
        raise ValueError("Frozen full-pool scientific protocol differs")
    previous = verify_update_chain(output, plan)
    if (previous != receipt.get("update_chain_sha256")
            or _read(output / "update_commit.json") != {
                "update": 100, "receipt_sha256": previous}):
        raise ValueError("100-update final atomic pointer differs")
    for update in range(1, 101):
        row = _read(output / "updates" / f"update-{update:04d}.json")
        indices = plan[(update - 1) * 16:update * 16]
        validate_original_rows(row.get("rows", []),
                               [train_ids[index] for index in indices],
                               [int(train_ids[index].split("-")[1]) for index in indices])
        if (row.get("transitions") != sum(
                int(train_ids[index].split("-")[1]) for index in indices)
                or row.get("model_finite66") is not True
                or row.get("parent_sha256") != PARENT_SHA):
            raise ValueError(f"Update {update} certificate or transition count differs")
    pointers = receipt.get("checkpoint_pointer_sha256")
    if (type(pointers) is not dict or set(pointers) !=
            {str(number) for number in core.CHECKPOINT_UPDATES}
            or len(list(checkpoints.glob("milestone-*"))) != 6):
        raise ValueError("Exactly six immutable checkpoint milestones required")
    for update in core.CHECKPOINT_UPDATES:
        state = verify_milestone(checkpoints, update=update,
                                 expected_pointer_sha256=pointers[str(update)])
        counts = Counter(plan[:update * 16])
        if state["exposure"] != [counts[index] for index in range(300)]:
            raise ValueError("Checkpoint model/exposure identity differs")
    candidates = []
    for update in core.CHECKPOINT_UPDATES:
        candidate = _read(output / f"candidate-{update:04d}.json")
        expected = candidate_receipt(update, candidate["endpoint"], pointers[str(update)])
        if candidate != expected:
            raise ValueError("VAL15 candidate checkpoint mismatch")
        candidates.append(candidate)
    selected_update = core.choose_checkpoint(candidates)
    choice = _read(output / "selection_choice.json")
    if (choice.get("update") != selected_update
            or choice.get("selection_only") is not True
            or choice.get("gate_evaluated") is not False
            or choice.get("candidate_sha256") != _hashes(
                output / f"candidate-{number:04d}.json"
                for number in core.CHECKPOINT_UPDATES)
            or sha(output / "selection_choice.json") !=
               receipt.get("selection_choice_sha256")
            or receipt.get("selection_update") != selected_update):
        raise ValueError("Selection15 checkpoint choice was not frozen")
    endpoints = _read(output / "endpoints.json")
    aggregate = screen_from_endpoints(selected_update, endpoints)
    if (sha(output / "endpoints.json") != receipt.get("endpoints_sha256")
            or _read(output / "screen_pending.json") != aggregate):
        raise ValueError("Unselected or modified TRAIN/VAL gate endpoint")
    return aggregate


def finalize(root: Path, *, observed_session: int, observed_pid: int,
             observed_returncode: int, expected_source_gate_sha256: str,
             extra_reserve: float = 1200., clock=time.time) -> dict:
    """One-use root publication, after actual owner session exit0 only."""
    root = Path(root).resolve()
    stage, output = root / "diagnostics" / RUN, root / "results" / RUN
    attempt = stage / "finalize.attempt.json"
    fd = os.open(attempt, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "session": observed_session}, stream)
    claim = stage / "finalize.claim"
    fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "session": observed_session}, stream)
    published = False
    try:
        summary, budget = _read(output / "summary.json"), _read(stage / "budget.json")
        aggregate = _verify_evidence(
            root, summary, budget, observed_session=observed_session,
            observed_pid=observed_pid, observed_returncode=observed_returncode,
            expected_source_gate_sha256=expected_source_gate_sha256,
            now=clock())
        now = clock()
        reserve = max(1200., float(extra_reserve))
        elapsed = max(float(budget["elapsed_seconds"]), now - EPOCH) + reserve
        if (not math.isfinite(reserve) or not math.isfinite(elapsed)
                or elapsed >= DEADLINE - EPOCH or now + reserve >= DEADLINE):
            raise TimeoutError("Original continuous budget cannot contain publication tail")
        if _read(claim) != {"pid": os.getpid(), "session": observed_session}:
            raise ValueError("Finalizer claim changed")
        claim.unlink()
        if clock() >= DEADLINE or clock() - EPOCH >= elapsed:
            raise TimeoutError("Publication exceeded reserved tail before commit")
        result = commit_publication(stage, output, aggregate, elapsed=elapsed)
        if clock() >= DEADLINE or clock() - EPOCH >= elapsed:
            raise TimeoutError("Publication exceeded reserved tail after commit")
        published = True
        return result
    finally:
        if not published and (output / "summary.json").exists():
            budget = _read(stage / "budget.json")
            if budget.get("session_start_utc") is None and budget.get("sessions") == 1:
                row = _read(output / "summary.json")
                row.pop("aggregate", None)
                row.update(status="failed_no_comparison", complete=False,
                           owner_exit_verified=False, safety_verified=False)
                budget.update(status="failed_closure", complete=False,
                              elapsed_seconds=max(float(budget.get("elapsed_seconds", 0)),
                                                  clock() - EPOCH) + 5)
                atomic_json(stage / "budget.json", budget)
                atomic_json(output / "summary.json", row)
        if claim.exists():
            if _read(claim) != {"pid": os.getpid(), "session": observed_session}:
                raise ValueError("Finalizer claim changed during cleanup")
            claim.unlink()


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("worker",))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    return run_owned(args.root)


if __name__ == "__main__":
    raise SystemExit(main())

