"""One-use BC4 first4-versus-spread4 PPO stage and actual-exit publication."""

import json
import math
import os
from pathlib import Path
import secrets
import time
from types import SimpleNamespace

import numpy as np
import torch

from experiments import ppo_multistate_credit_signal_20261023 as signal
from experiments import ppo_multistate_credit_core_20261023 as core
from experiments import ppo_first_multi_alt_ab_20261021 as prior_stage
from experiments.critic_probe.runner import (
    atomic_json, load_probe_checkpoint, save_probe_checkpoint, capture_identity)
from experiments.critic_probe.trajectory import REWARD_SCALE, sha
from experiments.critic_warmup_probe import FORMAL_CONFIG
from experiments.ppo_first_multi_alt_offline_loader_20261017 import (
    authenticate_sealed_parent, load_sealed_bc4)
from experiments.ppo_progress_batch_probe_20261009 import (
    paired_comparison, screening_gate)
from experiments.tiny_overfit_probe_20261006 import file_hashes
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.synthetic.day_audit import load_day_instances
from vehicle_task_rl.training.day_entrypoint import RunLock, process_alive


RUN = "ppo_multistate_credit_ab_20261023"
EPOCH = 1792691880
DEADLINE = 1792735080
NO_NEW_COMPUTE = 1792731480


def _read(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _hashes(paths):
    return {str(path): sha(path) for path in paths}


def source_paths(root: Path) -> tuple[Path, ...]:
    root = Path(root).resolve()
    current = (root / "experiments/ppo_multistate_credit_signal_20261023.py",
               root / "experiments/ppo_multistate_credit_core_20261023.py",
               root / "experiments/ppo_multistate_credit_ab_20261023.py",
               root / "tests/day/test_ppo_multistate_credit_signal_20261023.py",
               root / "tests/day/test_ppo_multistate_credit_core_20261023.py",
               root / "tests/day/test_ppo_multistate_credit_ab_20261023.py",
               root / "docs/superpowers/specs/2026-10-23-ppo-multistate-credit-design.md",
               root / "docs/superpowers/plans/2026-10-23-ppo-multistate-credit.md",
               root / "experiments/ppo_first_multi_alt_ab_kernel_20261021.py",
               root / "experiments/ppo_first_multi_alt_ab_20261021.py",
               root / "experiments/ppo_first_multi_alt_offline_loader_20261017.py",
               root / "experiments/ppo_progress_kernel_20261009.py")
    return tuple(sorted(set((*current, *prior_stage.signal.source_paths(root)))))


def prior_paths(root: Path) -> tuple[Path, ...]:
    root = Path(root).resolve()
    own = set(source_paths(root))
    paths = []
    for name in ("results", "checkpoints", "experiments", "tests", "snapshots"):
        folder = root / name
        paths.extend(path for path in folder.rglob("*") if path.is_file()
                     and not path.is_relative_to(folder / RUN)
                     and (name in ("results", "checkpoints", "snapshots")
                          or path.suffix == ".py") and path not in own)
    for folder in (root / "diagnostics").glob("*"):
        if folder.is_dir() and folder.name != RUN:
            paths.extend(path for path in folder.iterdir() if path.is_file()
                         and path.suffix in (".json", ".md", ".py", ".yaml", ".yml"))
    return tuple(sorted(set(paths)))


def capture_baseline(root: Path) -> dict:
    root = Path(root).resolve()
    return {"source": _hashes(source_paths(root)),
            "protected": capture_identity({**FORMAL_CONFIG, "project_root": str(root)}),
            "prior": file_hashes(prior_paths(root))}


def prepare_inputs(root: Path, *, device: str) -> dict:
    root = Path(root).resolve()
    prior_stage.accept_screen(root)
    config = ExperimentConfig.load(root / "configs/train_day_v2.yaml")
    parent_path = config.checkpoints_dir / "best_validation.pt"
    authenticate_sealed_parent(config, parent_path, signal.prior.PARENT_SHA)
    manifest = _read(config.processed_dir / "manifest.json")
    paths = prior_stage.formal_input_paths(root, config, manifest)
    input_hashes = _hashes(paths)
    parent, schema, approval = load_sealed_bc4(
        config, parent_path, signal.prior.PARENT_SHA, device)
    training_all = load_day_instances(config.processed_dir, "train")
    validation_all = load_day_instances(config.processed_dir, "validation")
    training = tuple(sorted((day for day in training_all
                             if day.instance_id in {f"train-{scale}-{index:03d}"
                                                    for scale in (60, 80, 100)
                                                    for index in range(4)}),
                            key=lambda day: (day.n_tasks, day.instance_id)))
    validation = tuple(sorted(validation_all,
                              key=lambda day: (day.n_tasks, day.instance_id)))
    expected_validation = [f"validation-{scale}-{index:03d}"
                           for scale in (60, 80, 100) for index in range(15)]
    if (len(training_all) != 300 or len(validation_all) != 45
            or [day.instance_id for day in validation] != expected_validation
            or len(training) != 12 or len(core.episode_plan(training, core.SEED)) != 96
            or _hashes(paths) != input_hashes):
        raise ValueError("Frozen TRAIN300/validation45 input set changed during load")
    return {"parent": parent, "schema": schema, "training": training,
            "validation": validation, "input_hashes": input_hashes,
            "approval": approval}


def validate_branch(row: dict, expected_id: str) -> bool:
    scale = int(expected_id.split("-")[1])
    mode = row.get("mode")
    positions = (0,) if mode == "first4" else signal.positions(scale)
    paths = [row.get("original_actions"), *[branch.get("actions")
                                                for branch in row.get("branches", [])]]
    if (mode not in core.NAMES or row.get("instance_id") != expected_id
            or row.get("scale") != scale or row.get("complete") is not True
            or tuple(row.get("changed_positions", ())) != positions
            or row.get("filtered_candidates") != 0
            or len(row.get("branches", [])) != 4 or len(paths) != 5):
        raise ValueError("Incomplete or foreign four-branch TRAIN day")
    for path in paths:
        if (type(path) is not list or len(path) != scale
                or any(type(pair) is not list or len(pair) != 2
                       or any(type(value) is not int or value < 0 for value in pair)
                       for pair in path)
                or sorted(pair[1] for pair in path) != list(range(scale))):
            raise ValueError("Incomplete branch action path")
    original_tardiness = row.get("original_tardiness")
    if (type(original_tardiness) not in (int, float)
            or not math.isfinite(original_tardiness) or original_tardiness < 0
            or type(row.get("original_makespan")) not in (int, float)
            or not math.isfinite(row["original_makespan"])
            or not 0 <= row["original_makespan"] <= 720 + 1e-8):
        raise ValueError("Unsafe original day")
    by_position = {}
    for branch in row["branches"]:
        position = branch.get("position")
        cost = branch.get("total_tardiness")
        makespan = branch.get("makespan")
        if (type(position) is not int or position not in positions
                or branch.get("complete") is not True
                or branch.get("filtered_candidates") != 0
                or branch.get("forced_pair") != branch["actions"][position]
                or branch["actions"][:position] != paths[0][:position]
                or type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0
                or type(makespan) not in (int, float) or not math.isfinite(makespan)
                or not 0 <= makespan <= 720 + 1e-8
                or not math.isclose(-branch.get("reward", float("nan")) * REWARD_SCALE,
                                    cost, abs_tol=1e-7)):
            raise ValueError("Unsafe or wrong-prefix counterfactual branch")
        by_position.setdefault(position, []).append(cost)
    if ({position: len(values) for position, values in by_position.items()}
            != {position: (4 if mode == "first4" else 1) for position in positions}):
        raise ValueError("Wrong counterfactual allocation")
    credits = row.get("raw_credits", {})
    if (not isinstance(credits, dict) or len(credits) != len(positions)
            or any(type(credits.get(position, credits.get(str(position)))) not in (int, float)
                   or not math.isfinite(credits.get(position, credits.get(str(position))))
                   or not math.isclose(credits.get(position, credits.get(str(position))),
                                       (sum(by_position[position]) / len(by_position[position])
                                        - original_tardiness) / REWARD_SCALE,
                                       abs_tol=1e-9)
                   for position in positions)):
        raise ValueError("Counterfactual actor credit differs")
    return True


def publish_pair(directory: Path, arms: dict, *, block: int,
                 identity: dict, counts: list[int]) -> dict:
    directory = Path(directory)
    receipt_path = directory / f"pair-{block:02d}.json"
    if (block not in range(1, 7) or set(arms) != set(core.NAMES)
            or len(counts) != 12 or any(type(value) is not int or value < 0
                                          for value in counts)
            or receipt_path.exists()):
        raise FileExistsError("Invalid or repeated paired commit")
    states = {}
    for name in core.NAMES:
        arm = arms[name]
        state = {key: value.detach().cpu().clone()
                 for key, value in arm["model"].state_dict().items()}
        if (arm["counts"] != counts or len(state) != 66
                or any(not bool(torch.isfinite(value).all())
                       for value in state.values())):
            raise ValueError("Both matched arms require 66 finite tensors and equal counts")
        states[name] = state
    pointers = {}
    for name in core.NAMES:
        path = directory / name / f"pair-{block:04d}.pt"
        if path.exists():
            raise FileExistsError("Pair checkpoint already exists")
        payload = {"run": RUN, "seed": core.SEED, "arm": name,
                   "block": block, "counts": counts, "identity": identity,
                   "model_state": states[name], "resume_authorized": False}
        pointer_sha = save_probe_checkpoint(path, payload)
        pointers[name] = {"path": str(path), "sha256": pointer_sha,
                          "tensor_count": len(states[name])}
    receipt = {"run": RUN, "seed": core.SEED, "block": block,
               "counts": counts, "identity": identity, "arms": pointers}
    atomic_json(receipt_path, receipt)
    return receipt


def verify_pair(directory: Path, receipt: dict, identity: dict) -> bool:
    directory = Path(directory)
    block = receipt.get("block")
    if (receipt.get("run") != RUN or receipt.get("seed") != core.SEED
            or receipt.get("identity") != identity or block not in range(1, 7)
            or set(receipt.get("arms", {})) != set(core.NAMES)
            or _read(directory / f"pair-{block:02d}.json") != receipt):
        raise ValueError("Foreign or incomplete paired receipt")
    for name in core.NAMES:
        row = receipt["arms"][name]
        path = (directory / name / f"pair-{block:04d}.pt").resolve()
        if (Path(row["path"]).resolve() != path or sha(path) != row["sha256"]
                or row.get("tensor_count") != 66):
            raise ValueError("Pair checkpoint pointer identity changed")
        state = load_probe_checkpoint(path)
        tensors = state["model_state"]
        if (state["run"] != RUN or state["seed"] != core.SEED
                or state["arm"] != name or state["block"] != block
                or state["counts"] != receipt["counts"]
                or state["identity"] != identity
                or state["resume_authorized"] is not False
                or len(tensors) != 66
                or any(not bool(torch.isfinite(value).all())
                       for value in tensors.values())):
            raise ValueError("Pair checkpoint weights or identity changed")
    return True


def _check_endpoint(endpoint: dict, ids: list[str]) -> None:
    days = [SimpleNamespace(instance_id=identifier,
                            n_tasks=int(identifier.split("-")[1]))
            for identifier in ids]
    prior_stage._check_endpoint(endpoint, days)


def assess_endpoints(endpoints: dict) -> dict:
    expected = {"train": [f"train-{scale}-{index:03d}"
                          for scale in (60, 80, 100) for index in range(4)],
                "validation": [f"validation-{scale}-{index:03d}"
                               for scale in (60, 80, 100) for index in range(15)]}
    if set(endpoints) != {"initial", "arms"} or set(endpoints["arms"]) != set(core.NAMES):
        raise ValueError("Only BC4 and the two matched arms may compare")
    for split, ids in expected.items():
        for model in (endpoints["initial"], *endpoints["arms"].values()):
            _check_endpoint(model[split], ids)
    comparisons = {split: {name: paired_comparison(endpoints["arms"][name][split],
                                                      endpoints["initial"][split])
                           for name in core.NAMES} for split in expected}
    spread_vs_first = {split: paired_comparison(
        endpoints["arms"]["spread4"][split],
        endpoints["arms"]["first4"][split]) for split in expected}
    screening = {name: screening_gate(endpoints["arms"][name], endpoints["initial"])
                 for name in core.NAMES}
    passed = (screening["spread4"]["passed"]
              and all(spread_vs_first[split]["delta_minutes"] < -1e-8
                      for split in expected))
    return {"comparisons_vs_BC4": comparisons,
            "spread4_vs_first4": spread_vs_first, "screening": screening,
            "predeclared_screen_passed": bool(passed), "single_seed_only": True,
            "test_evaluation": False, "pure_model_test_claim": False,
            "stable_gain_claim": False}


def publication_gate(summary: dict, budget: dict, owner_exit: dict, *,
                     observed_session: int, observed_pid: int,
                     observed_returncode: int, expected_nonce: str,
                     locks_clear: bool, owner_process_alive: bool,
                     now: float) -> bool:
    if (type(observed_session) is not int or observed_session <= 0
            or type(observed_pid) is not int or observed_pid <= 0
            or type(observed_returncode) is not int or observed_returncode != 0
            or owner_exit != {"session_id": observed_session,
                              "actual_pid": observed_pid,
                              "returncode": 0, "nonce": expected_nonce}
            or locks_clear is not True or owner_process_alive is not False):
        raise ValueError("Matching real owner exit0, nonce and cleared locks required")
    if (summary.get("status") != "verified_pending_owner_exit"
            or summary.get("complete") is not False
            or summary.get("training_complete") is not True
            or summary.get("safety_verified") is not True
            or summary.get("formal_data_modified") is not False
            or summary.get("blocks_completed") != 6
            or summary.get("test_days_read") is not False
            or budget.get("epoch") != EPOCH or budget.get("deadline") != DEADLINE
            or budget.get("status") != "pending_owner_exit"
            or budget.get("sessions") != 1 or budget.get("owner_pid") is not None
            or budget.get("session_start_utc") is not None):
        raise ValueError("Incomplete or active formal stage cannot publish")
    elapsed = budget.get("elapsed_seconds")
    if (type(elapsed) not in (int, float) or not math.isfinite(elapsed)
            or elapsed < 0 or elapsed >= DEADLINE - EPOCH
            or not math.isfinite(now) or now < EPOCH or now + 600 >= DEADLINE):
        raise TimeoutError("Original continuous publication window exhausted")
    return True


def _run_formal(root: Path, *, nonce: str, clock=time.time) -> None:
    root = Path(root).resolve()
    output = root / "results" / RUN
    stage = root / "diagnostics" / RUN
    checkpoints = root / "checkpoints" / RUN
    identity = _read(stage / "owner_identity.json")
    if (identity.get("actual_pid") != os.getpid() or identity.get("nonce") != nonce
            or _read(stage / "owner.claim") != {"actual_pid": os.getpid(),
                                                  "nonce": nonce}
            or checkpoints.exists()):
        raise ValueError("Only fresh claimed actual owner may run formal A/B")
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen A/B requires existing CUDA")
    torch.set_num_threads(2)
    stop = lambda: clock() >= NO_NEW_COMPUTE
    if stop():
        raise TimeoutError("Formal cutoff already reached")
    baseline = capture_baseline(root)
    snapshots = stage / "snapshots"
    for name, value in baseline.items():
        atomic_json(snapshots / f"{name}_before.json", value)
    prepared = prepare_inputs(root, device="cuda")
    inputs = prepared["input_hashes"]
    if _hashes(map(Path, inputs)) != inputs or capture_baseline(root) != baseline:
        raise ValueError("Frozen input/source/protected/prior changed before optimizer")
    parent, schema = prepared["parent"], prepared["schema"]
    training, validation = prepared["training"], prepared["validation"]
    plan = core.episode_plan(training, core.SEED)
    if len(plan) != 96 or any(plan.count(index) != 8 for index in range(12)):
        raise ValueError("Frozen complete-day exposure differs")
    protocol = {"run": RUN, "seed": core.SEED, "epoch": EPOCH,
                "deadline": DEADLINE, "no_new_compute": NO_NEW_COMPUTE,
                "arms": list(core.NAMES), "plan": list(plan),
                "training_ids": [day.instance_id for day in training],
                "validation_ids": [day.instance_id for day in validation],
                "parent_sha256": signal.prior.PARENT_SHA,
                "source_sha256": baseline["source"], "input_sha256": inputs,
                "protected_before_sha256": sha(snapshots / "protected_before.json"),
                "prior_before_sha256": sha(snapshots / "prior_before.json"),
                "gamma": 1., "gae_lambda": 1.,
                "four_continuations_per_original": True,
                "credit_modes": {"first4": [0], "spread4": [0, .25, .5, .75]},
                "ect_filter_disabled": True, "test_days_read": False,
                "best_checkpoint_selection": False, "single_seed_only": True}
    atomic_json(output / "protocol.json", protocol)
    atomic_json(stage / "source_gate.json", baseline["source"])
    atomic_json(stage / "input_gate.json", inputs)
    parent_weights = {key: value.detach().cpu().clone()
                      for key, value in parent.state_dict().items()}
    if (len(parent_weights) != 66
            or any(not bool(torch.isfinite(value).all())
                   for value in parent_weights.values())):
        raise ValueError("Frozen BC4 must have 66 finite tensors")
    pair_identity = {"protocol_sha256": sha(output / "protocol.json"),
                     "parent_sha256": signal.prior.PARENT_SHA,
                     "source_gate_sha256": sha(stage / "source_gate.json"),
                     "input_gate_sha256": sha(stage / "input_gate.json")}
    with RunLock(output):
        arms = core.make_arms(parent, schema, stop)
        if any(len(arm["model"].state_dict()) != 66
               or any(not torch.equal(value.detach().cpu(), parent_weights[key])
                      for key, value in arm["model"].state_dict().items())
               for arm in arms.values()):
            raise ValueError("Independent arms did not start at identical BC4")
        summary = _read(output / "summary.json")
        summary.update(status="training", training_started=True,
                       actual_pid=os.getpid(), nonce=nonce)
        atomic_json(output / "summary.json", summary)
        for block in range(1, 7):
            if stop():
                raise TimeoutError("Before complete matched block")
            ordinal = (block - 1) * 16
            indices = plan[ordinal:ordinal + 16]
            result = core.train_block(arms, training, schema, indices,
                                      seed=core.SEED, ordinal=ordinal,
                                      should_stop=stop)
            for name in core.NAMES:
                rows = result[name]["rows"]
                if (len(rows) != 16 or result[name]["counterfactual_branches"] != 64
                        or result[name]["transitions"] !=
                        sum(training[index].n_tasks for index in indices)):
                    raise ValueError("Incomplete matched original/alternative block")
                for index, row in zip(indices, rows):
                    validate_branch(row, training[index].instance_id)
            if arms["first4"]["counts"] != arms["spread4"]["counts"]:
                raise ValueError("Unequal paired exposure")
            receipt = publish_pair(checkpoints, arms, block=block,
                                   identity=pair_identity,
                                   counts=list(arms["first4"]["counts"]))
            verify_pair(checkpoints, receipt, pair_identity)
            block_path = output / f"block-{block:02d}.json"
            atomic_json(block_path, {"block": block, "indices": list(indices),
                                     "arms": result,
                                     "pair_receipt_sha256":
                                     sha(checkpoints / f"pair-{block:02d}.json")})
            atomic_json(output / "pair_commit.json", {
                "block": block, "block_sha256": sha(block_path),
                "pair_receipt_sha256": sha(checkpoints / f"pair-{block:02d}.json")})
            summary = _read(output / "summary.json")
            summary["blocks_completed"] = block
            atomic_json(output / "summary.json", summary)
            print(f"matched_block={block}/6", flush=True)
        if any(arm["counts"] != [8] * 12 for arm in arms.values()):
            raise ValueError("Six blocks did not provide equal eightfold exposure")
        endpoints = core.evaluate_endpoints(parent, arms, training, validation,
                                            schema, stop)
        for split, days in (("train", training), ("validation", validation)):
            ids = [day.instance_id for day in days]
            _check_endpoint(endpoints["initial"][split], ids)
            for name in core.NAMES:
                _check_endpoint(endpoints["arms"][name][split], ids)
        verify_pair(checkpoints, _read(checkpoints / "pair-06.json"), pair_identity)
        for name in core.NAMES:
            saved = load_probe_checkpoint(checkpoints / name / "pair-0006.pt")["model_state"]
            if (len(saved) != 66
                    or any(not torch.equal(value.detach().cpu(), saved[key])
                           for key, value in arms[name]["model"].state_dict().items())):
                raise ValueError("Evaluated final model differs from paired checkpoint")
        if (any(not torch.equal(value, parent.state_dict()[key].detach().cpu())
                for key, value in parent_weights.items())
                or _hashes(map(Path, inputs)) != inputs):
            raise ValueError("Frozen parent or input changed during formal run")
        atomic_json(output / "endpoints.json", endpoints)
        after = capture_baseline(root)
        for name, value in after.items():
            atomic_json(snapshots / f"{name}_after.json", value)
        if after != baseline:
            raise ValueError("Old source/protected/prior identity changed")
        sealed_files = [output / "protocol.json", output / "endpoints.json",
                        output / "pair_commit.json",
                        *(output / f"block-{block:02d}.json" for block in range(1, 7)),
                        *(checkpoints / f"pair-{block:02d}.json" for block in range(1, 7)),
                        *checkpoints.rglob("*.pt")]
        receipt = {"run": RUN, "seed": core.SEED, "actual_pid": os.getpid(),
                   "nonce": nonce, "blocks_completed": 6,
                   "counts": {name: arms[name]["counts"] for name in core.NAMES},
                   "protocol_sha256": sha(output / "protocol.json"),
                   "endpoints_sha256": sha(output / "endpoints.json"),
                   "pair_commit_sha256": sha(output / "pair_commit.json"),
                   "source_gate_sha256": sha(stage / "source_gate.json"),
                   "input_gate_sha256": sha(stage / "input_gate.json"),
                   "parent_finite66": True, "final_finite66": True,
                   "test_days_read": False, "ect_filter_disabled": True,
                   "files": _hashes(sealed_files)}
        atomic_json(output / "verification_receipt.json", receipt)
    if any((output / name).exists() for name in ("run.lock", "run.lock.claim")):
        raise ValueError("Run lock remained after complete paired worker")
    summary = _read(output / "summary.json")
    summary.update(status="verified_pending_owner_exit", complete=False,
                   training_complete=True, safety_verified=True,
                   formal_data_modified=False, blocks_completed=6,
                   receipt_sha256=sha(output / "verification_receipt.json"),
                   test_days_read=False, ect_filter_disabled=True)
    atomic_json(output / "summary.json", summary)


def _verify_evidence(root: Path, summary: dict, budget: dict, *,
                     observed_session: int, observed_pid: int,
                     observed_returncode: int,
                     expected_source_gate_sha256: str, now: float) -> dict:
    root = Path(root).resolve()
    stage, output = root / "diagnostics" / RUN, root / "results" / RUN
    owner = _read(stage / "owner_identity.json")
    locks_clear = not any(path.exists() for path in
                          (stage / "owner.claim", output / "run.lock",
                           output / "run.lock.claim"))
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
            or receipt.get("blocks_completed") != 6
            or receipt.get("counts") != {name: [8] * 12 for name in core.NAMES}
            or receipt.get("parent_finite66") is not True
            or receipt.get("final_finite66") is not True
            or receipt.get("test_days_read") is not False
            or receipt.get("ect_filter_disabled") is not True
            or sha(output / "verification_receipt.json") != summary.get("receipt_sha256")):
        raise ValueError("Actual owner or six-block verification receipt differs")
    checkpoints = root / "checkpoints" / RUN
    files = receipt.get("files")
    expected_files = {str(path) for path in
                      (output / "protocol.json", output / "endpoints.json",
                       output / "pair_commit.json",
                       *(output / f"block-{block:02d}.json" for block in range(1, 7)),
                       *(checkpoints / f"pair-{block:02d}.json" for block in range(1, 7)),
                       *checkpoints.rglob("*.pt"))}
    if (type(files) is not dict or set(files) != expected_files
            or _hashes(map(Path, files)) != files):
        raise ValueError("Exact six-block output inventory differs")
    prior_stage.accept_screen(root)
    baseline = {name: _read(stage / "snapshots" / f"{name}_before.json")
                for name in ("source", "protected", "prior")}
    after = {name: _read(stage / "snapshots" / f"{name}_after.json")
             for name in ("source", "protected", "prior")}
    if (baseline != after or capture_baseline(root) != baseline
            or baseline["source"] != _read(stage / "source_gate.json")
            or type(expected_source_gate_sha256) is not str
            or len(expected_source_gate_sha256) != 64
            or sha(stage / "source_gate.json") != expected_source_gate_sha256):
        raise ValueError("Source, protected or prior pre/post identity changed")
    input_gate = _read(stage / "input_gate.json")
    config = ExperimentConfig.load(root / "configs/train_day_v2.yaml")
    manifest = _read(config.processed_dir / "manifest.json")
    if (set(input_gate) != set(map(str, prior_stage.formal_input_paths(root, config, manifest)))
            or len(input_gate) != 352 or _hashes(map(Path, input_gate)) != input_gate
            or sha(stage / "source_gate.json") != receipt.get("source_gate_sha256")
            or sha(stage / "input_gate.json") != receipt.get("input_gate_sha256")):
        raise ValueError("Exact authenticated TRAIN300/validation45 input seal differs")
    parent_path = config.checkpoints_dir / "best_validation.pt"
    payload, _, _ = authenticate_sealed_parent(
        config, parent_path, signal.prior.PARENT_SHA)
    if (len(payload["model_state"]) != 66
            or any(not bool(torch.isfinite(value).all())
                   for value in payload["model_state"].values())):
        raise ValueError("Frozen BC4 parent tensors differ")
    protocol_path = output / "protocol.json"
    protocol = _read(protocol_path)
    train_ids = [f"train-{scale}-{index:03d}"
                 for scale in (60, 80, 100) for index in range(4)]
    validation_ids = [f"validation-{scale}-{index:03d}"
                      for scale in (60, 80, 100) for index in range(15)]
    generator = np.random.default_rng(core.SEED)
    plan = [int(index) for _ in range(2)
            for index in generator.permutation(12) for _ in range(4)]
    if (sha(protocol_path) != receipt.get("protocol_sha256")
            or protocol.get("run") != RUN or protocol.get("seed") != core.SEED
            or protocol.get("epoch") != EPOCH or protocol.get("deadline") != DEADLINE
            or protocol.get("no_new_compute") != NO_NEW_COMPUTE
            or protocol.get("arms") != list(core.NAMES)
            or protocol.get("plan") != plan
            or protocol.get("training_ids") != train_ids
            or protocol.get("validation_ids") != validation_ids
            or protocol.get("source_sha256") != baseline["source"]
            or protocol.get("input_sha256") != input_gate
            or protocol.get("parent_sha256") != signal.prior.PARENT_SHA
            or protocol.get("protected_before_sha256") !=
               sha(stage / "snapshots" / "protected_before.json")
            or protocol.get("prior_before_sha256") !=
               sha(stage / "snapshots" / "prior_before.json")
            or protocol.get("gamma") != 1. or protocol.get("gae_lambda") != 1.
            or protocol.get("four_continuations_per_original") is not True
            or protocol.get("credit_modes") !=
               {"first4": [0], "spread4": [0, .25, .5, .75]}
            or protocol.get("ect_filter_disabled") is not True
            or protocol.get("test_days_read") is not False
            or protocol.get("best_checkpoint_selection") is not False):
        raise ValueError("Frozen causal protocol or exposure differs")
    pair_identity = {"protocol_sha256": receipt["protocol_sha256"],
                     "parent_sha256": signal.prior.PARENT_SHA,
                     "source_gate_sha256": receipt["source_gate_sha256"],
                     "input_gate_sha256": receipt["input_gate_sha256"]}
    if (len(list(checkpoints.glob("pair-??.json"))) != 6
            or len(list(output.glob("block-??.json"))) != 6):
        raise ValueError("Exactly six atomic matched blocks required")
    counts = [0] * 12
    compute_seconds = {name: 0. for name in core.NAMES}
    for block in range(1, 7):
        indices = plan[(block - 1) * 16:block * 16]
        for index in indices:
            counts[index] += 1
        pair_path = checkpoints / f"pair-{block:02d}.json"
        pair = _read(pair_path)
        if pair.get("counts") != counts or pair.get("identity") != pair_identity:
            raise ValueError("Paired checkpoint count or identity differs")
        verify_pair(checkpoints, pair, pair_identity)
        row = _read(output / f"block-{block:02d}.json")
        if (row.get("block") != block or row.get("indices") != indices
                or row.get("pair_receipt_sha256") != sha(pair_path)
                or set(row.get("arms", {})) != set(core.NAMES)):
            raise ValueError("Matched block evidence differs")
        for name in core.NAMES:
            arm = row["arms"][name]
            if (arm.get("counts") != counts or len(arm.get("rows", [])) != 16
                    or arm.get("counterfactual_branches") != 64
                    or arm.get("transitions") !=
                    sum(int(train_ids[index].split("-")[1]) for index in indices)):
                raise ValueError("Incomplete arm exposure or alternative branches")
            for index, branch in zip(indices, arm["rows"]):
                validate_branch(branch, train_ids[index])
            stats, cost = arm.get("optimization", {}), arm.get("compute_seconds")
            if (not stats or any(type(value) not in (int, float)
                                 or not math.isfinite(value) for value in stats.values())
                    or stats.get("optimized_transitions", 0) <= 0
                    or stats.get("full_buffer_diagnostics_complete") != 1
                    or type(cost) not in (int, float)
                    or not math.isfinite(cost) or cost < 0):
                raise ValueError("Optimization coverage/KL or compute cost invalid")
            compute_seconds[name] += cost
    commit = _read(output / "pair_commit.json")
    if (counts != [8] * 12 or commit != {
            "block": 6, "block_sha256": sha(output / "block-06.json"),
            "pair_receipt_sha256": sha(checkpoints / "pair-06.json")}
            or sha(output / "pair_commit.json") != receipt.get("pair_commit_sha256")
            or sha(output / "endpoints.json") != receipt.get("endpoints_sha256")):
        raise ValueError("Final paired pointer or endpoint seal differs")
    endpoints = _read(output / "endpoints.json")
    for split, ids in (("train", train_ids), ("validation", validation_ids)):
        _check_endpoint(endpoints["initial"][split], ids)
        for name in core.NAMES:
            _check_endpoint(endpoints["arms"][name][split], ids)
    return {"endpoints": endpoints, "compute_seconds_by_arm": compute_seconds}


def finalize(root: Path, *, observed_session: int, observed_pid: int,
             observed_returncode: int, expected_source_gate_sha256: str,
             extra_reserve: float = 900., clock=time.time) -> dict:
    """One-use root publication; summary.json is the final atomic commit."""
    root = Path(root).resolve()
    stage, output = root / "diagnostics" / RUN, root / "results" / RUN
    aggregate_path = output / "aggregate.json"
    if aggregate_path.exists() or (output / "aggregate.json.tmp").exists():
        raise FileExistsError("Aggregate already attempted; publication cannot retry")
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
        evidence = _verify_evidence(
            root, summary, budget, observed_session=observed_session,
            observed_pid=observed_pid, observed_returncode=observed_returncode,
            expected_source_gate_sha256=expected_source_gate_sha256, now=clock())
        aggregate = assess_endpoints(evidence["endpoints"])
        aggregate["compute_seconds_by_arm"] = evidence["compute_seconds_by_arm"]
        now = clock()
        reserve = max(600., float(extra_reserve))
        elapsed = max(float(budget["elapsed_seconds"]), now - EPOCH) + reserve
        if (not math.isfinite(reserve) or not math.isfinite(elapsed)
                or elapsed >= DEADLINE - EPOCH or now + reserve >= DEADLINE):
            raise TimeoutError("Original budget cannot contain publication tail")
        summary.update(status="complete", complete=True, owner_exit_verified=True,
                       training_complete=True, safety_verified=True,
                       formal_data_modified=False, aggregate=aggregate,
                       observed_session=observed_session,
                       assessment="single_seed_short_ab_only",
                       elapsed_seconds=elapsed,
                       publication_attempt_sha256=sha(attempt))
        budget.update(status="complete", complete=True, elapsed_seconds=elapsed)
        atomic_json(stage / "budget.json", budget)
        if clock() - EPOCH >= elapsed or clock() >= DEADLINE:
            raise TimeoutError("Publication exceeded reserved original tail")
        if _read(claim) != {"pid": os.getpid(), "session": observed_session}:
            raise ValueError("Finalizer claim changed before publication")
        claim.unlink()
        if claim.exists():
            raise OSError("Finalizer claim remained after removal")
        atomic_json(output / "summary.json", summary)
        published = True
        return {"complete": True,
                "predeclared_screen_passed": aggregate["predeclared_screen_passed"],
                "elapsed_seconds": elapsed}
    finally:
        if not published:
            if (output / "summary.json").exists():
                budget = _read(stage / "budget.json")
                if budget.get("session_start_utc") is None and budget.get("sessions") == 1:
                    row = _read(output / "summary.json")
                    row.pop("aggregate", None)
                    row.pop("aggregate_sha256", None)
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


def run_owned(root: Path, *, clock=time.time) -> int:
    root = Path(root).resolve()
    stage = root / "diagnostics" / RUN
    budget = _read(stage / "budget.json")
    if (budget.get("epoch") != EPOCH or budget.get("deadline") != DEADLINE
            or budget.get("limit_seconds") != DEADLINE - EPOCH
            or budget.get("no_new_compute") != NO_NEW_COMPUTE
            or budget.get("status") != "planned" or budget.get("sessions") != 0
            or budget.get("owner_pid") is not None
            or budget.get("session_start_utc") is not None
            or (root / "results" / RUN).exists()
            or (root / "checkpoints" / RUN).exists()
            or (stage / "owner.claim").exists()):
        raise FileExistsError("Not a fresh single-attempt stage")
    now = clock()
    if not math.isfinite(now) or now < EPOCH or now >= NO_NEW_COMPUTE - 600:
        raise TimeoutError("Insufficient original stage window or closure reserve")
    prior_stage.accept_screen(root)
    nonce = secrets.token_hex(16)
    claim = {"actual_pid": os.getpid(), "nonce": nonce}
    claim_path = stage / "owner.claim"
    fd = os.open(claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(claim, stream)
    output = root / "results" / RUN
    owned, succeeded = False, False
    try:
        budget.update(status="running", sessions=1, owner_pid=os.getpid(),
                      session_start_utc=now, elapsed_seconds=now - EPOCH)
        atomic_json(stage / "budget.json", budget)
        owned = True
        atomic_json(stage / "owner_identity.json", {**claim, "started_utc": now})
        output.mkdir(parents=True)
        atomic_json(output / "summary.json", {
            "run": RUN, "status": "running", "complete": False,
            "training_complete": False, "safety_verified": False,
            "formal_data_modified": False, "blocks_completed": 0,
            "test_days_read": False, "epoch": EPOCH, "deadline": DEADLINE})
        _run_formal(root, nonce=nonce, clock=clock)
        summary = _read(output / "summary.json")
        if (summary.get("status") != "verified_pending_owner_exit"
                or summary.get("training_complete") is not True
                or summary.get("safety_verified") is not True
                or summary.get("blocks_completed") != 6
                or summary.get("complete") is not False):
            raise ValueError("Only a complete safe paired worker may exit zero")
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


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("worker",))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    return run_owned(args.root)


if __name__ == "__main__":
    raise SystemExit(main())
