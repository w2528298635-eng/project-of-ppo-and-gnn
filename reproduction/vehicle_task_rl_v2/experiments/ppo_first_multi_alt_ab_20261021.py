"""Single-use offline-sealed BC4 versus first-decision-credit PPO A/B."""

import json
import math
import os
from pathlib import Path
import secrets
import time
from types import SimpleNamespace

import torch

from experiments.critic_probe.runner import (
    atomic_json, load_probe_checkpoint, save_probe_checkpoint)
from experiments.critic_probe.trajectory import REWARD_SCALE
from experiments.critic_probe.trajectory import sha
from experiments import ppo_first_multi_alt_signal_20261017 as signal
from experiments.ppo_first_multi_alt_offline_loader_20261017 import (
    authenticate_sealed_parent, load_sealed_bc4)
from experiments.rollout_batch_probe_20261008 import select_pools
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.synthetic.day_audit import load_day_instances
from vehicle_task_rl.training.day_entrypoint import RunLock, process_alive

from experiments import ppo_first_multi_alt_ab_core_20261021 as core


RUN = "ppo_first_multi_alt_offline_ab_20261021"
EPOCH = 1792519070
DEADLINE = 1792562270
NO_NEW_COMPUTE = 1792561070
SCREEN_REPORT_SHA = "becd5450d0138b22320aef9e54195508e14157656b1da431d48ad84467789b15"
SCREEN_SOURCE_GATE_SHA = "02bd143cded00cdd1d6364ab6ac15b8187d29f29acea50943bbadb5eee8cf0fb"


def _read(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _hashes(paths) -> dict:
    return {str(path): sha(path) for path in paths}


def accept_screen(root: Path) -> dict:
    """Bind the only accepted actual-exit TRAIN screen, not its narrative."""
    root = Path(root).resolve()
    stage = root / "diagnostics" / signal.SCREEN_RUN
    output = root / "results" / signal.SCREEN_RUN
    budget, summary = _read(stage / "budget.json"), _read(output / "summary.json")
    report_path = output / "gate_report.json"
    if (sha(report_path) != SCREEN_REPORT_SHA
            or sha(stage / "source_gate.json") != SCREEN_SOURCE_GATE_SHA
            or budget.get("status") != "complete_gate_pass"
            or budget.get("complete") is not True
            or budget.get("sessions") != 1
            or budget.get("owner_pid") is not None
            or budget.get("session_start_utc") is not None
            or not 0 <= budget.get("elapsed_seconds", -1) < budget.get("limit_seconds", 0)
            or summary.get("status") != "complete_gate_pass"
            or summary.get("complete") is not True
            or summary.get("safety_verified") is not True
            or summary.get("owner_exit_verified") is not True
            or summary.get("gate_report_sha256") != SCREEN_REPORT_SHA
            or summary.get("training_started") is not False
            or summary.get("validation_days_read") is not False
            or summary.get("test_days_read") is not False
            or (stage / "owner.claim").exists()):
        raise ValueError("Only the immutable completed actual-exit screen is accepted")
    report = _read(report_path)
    source_gate = _read(stage / "source_gate.json")
    input_gate = _read(stage / "input_gate.json")["hashes"]
    if (report.get("passed") is not True or report.get("rows") != 48
            or report.get("branches") != 240
            or report.get("nonzero_mean_rows", 0) < 8
            or report.get("informative_days", 0) < 4
            or report.get("informative_scales", 0) < 2
            or report.get("training_started") is not False
            or report.get("validation_days_read") is not False
            or report.get("source_sha256") != source_gate
            or report.get("input_sha256") != input_gate
            or len(input_gate) != 307
            or any(not Path(path).resolve().is_relative_to(root)
                   for path in (*source_gate, *input_gate))
            or _hashes(map(Path, source_gate)) != source_gate
            or _hashes(map(Path, input_gate)) != input_gate):
        raise ValueError("Accepted screen source, input or signal seal differs")
    config = ExperimentConfig.load(root / "configs/train_day_v2.yaml")
    manifest = _read(config.processed_dir / "manifest.json")
    if set(input_gate) != {str(path) for path in signal.screen_input_paths(root, config, manifest)}:
        raise ValueError("Accepted screen consumed-input inventory differs")
    return report


def formal_input_paths(root: Path, config, manifest: dict) -> tuple[Path, ...]:
    root = Path(root).resolve()
    base = signal.screen_input_paths(root, config, manifest)
    processed = Path(config.processed_dir).resolve()
    rows = [row for row in manifest["records"] if row["split"] == "validation"]
    expected = {f"validation-{scale}-{index:03d}" for scale in (60, 80, 100)
                for index in range(15)}
    if (len(rows) != 45 or {row["instance_id"] for row in rows} != expected
            or len({row["instance_path"] for row in rows}) != 45):
        raise ValueError("Exact 45 frozen validation input identities required")
    paths = tuple(sorted((processed / row["instance_path"]).resolve() for row in rows))
    if (any(not path.is_relative_to(processed) for path in paths)
            or any(not path.is_relative_to(root) for path in paths)
            or set(paths) & set(base)):
        raise ValueError("Validation input path escaped or overlaps TRAIN")
    return (*base, *paths)


def prepare_inputs(root: Path, *, device: str) -> dict:
    """Authenticate frozen sources, then and only then deserialize day instances."""
    root = Path(root).resolve()
    report = accept_screen(root)
    config = ExperimentConfig.load(root / "configs/train_day_v2.yaml")
    parent_path = config.checkpoints_dir / "best_validation.pt"
    authenticate_sealed_parent(config, parent_path, signal.PARENT_SHA)
    manifest = _read(config.processed_dir / "manifest.json")
    input_paths = formal_input_paths(root, config, manifest)
    input_hashes = _hashes(input_paths)
    parent, schema, approval = load_sealed_bc4(config, parent_path,
                                                signal.PARENT_SHA, device)
    training, validation = select_pools(
        load_day_instances(config.processed_dir, "train"),
        load_day_instances(config.processed_dir, "validation"))
    if (_hashes(input_paths) != input_hashes
            or len(training) != 12 or len(validation) != 6):
        raise ValueError("Frozen formal input changed during authenticated load")
    return {"config": config, "parent": parent, "schema": schema,
            "training": training, "validation": validation,
            "input_hashes": input_hashes, "approval": approval,
            "screen": report}


def validate_branch(row: dict, expected_id: str) -> bool:
    """One original plus exactly four unguarded complete 720-safe paths."""
    scale = int(expected_id.split("-")[1])
    paths = [row.get("original_actions"), *(row.get("alternative_full_actions") or [])]
    tardiness = [row.get("original_tardiness"), *(row.get("alternative_tardinesses") or [])]
    makespans = [row.get("original_makespan"), *(row.get("alternative_makespans") or [])]
    if (row.get("instance_id") != expected_id or row.get("scale") != scale
            or row.get("complete") is not True or row.get("original_complete") is not True
            or row.get("alternative_complete") != [True] * 4
            or row.get("filtered_candidates") != 0
            or any(len(group) != 4 for group in
                   (row.get("alternative_full_actions") or [],
                    row.get("alternative_tardinesses") or [],
                    row.get("alternative_makespans") or []))
            or len(paths) != 5 or len(tardiness) != 5 or len(makespans) != 5):
        raise ValueError("Incomplete or filtered four-alternative TRAIN branch")
    for path in paths:
        if (type(path) is not list or len(path) != scale
                or any(type(pair) is not list or len(pair) != 2
                       or any(type(value) is not int or value < 0 for value in pair)
                       for pair in path)
                or sorted(pair[1] for pair in path) != list(range(scale))):
            raise ValueError("Incomplete branch action path")
    if (row.get("original_action") != paths[0][0]
            or row.get("sampled_first_pair") != paths[0][0]
            or row.get("alternative_actions") != [path[0] for path in paths[1:]]
            or row.get("sampled_alternative_pairs") != [path[0] for path in paths[1:]]):
        raise ValueError("Sampled first-action branch provenance differs")
    if (any(type(x) not in (float, int) or not math.isfinite(x) or x < 0 for x in tardiness)
            or any(type(x) not in (float, int) or not math.isfinite(x)
                   or not 0 <= x <= 720 for x in makespans)
            or type(row.get("raw_advantage")) not in (float, int)
            or not math.isfinite(row["raw_advantage"])
            or not math.isclose(row["raw_advantage"],
                                (sum(tardiness[1:]) / 4 - tardiness[0]) / REWARD_SCALE,
                                abs_tol=1e-9)):
        raise ValueError("Nonfinite, unsafe or inconsistent branch return")
    return True


def publish_pair(directory: Path, arms: dict, *, block: int,
                 identity: dict, counts: list[int]) -> dict:
    """Two pointer generations, followed by one atomic pair receipt."""
    directory = Path(directory)
    receipt_path = directory / f"pair-{block:02d}.json"
    if (block not in range(1, 7) or set(arms) != set(core.NAMES)
            or len(counts) != 12 or any(type(value) is not int or value < 0 for value in counts)
            or receipt_path.exists()):
        raise ValueError("Invalid or repeated matched pair commit")
    states = {}
    for name in core.NAMES:
        arm = arms[name]
        state = {key: value.detach().cpu().clone()
                 for key, value in arm["model"].state_dict().items()}
        if (arm["counts"] != counts or not state
                or any(not bool(torch.isfinite(value).all()) for value in state.values())):
            raise ValueError("Both matched arms need finite weights and equal exposure")
        states[name] = state
    pointers = {}
    for name in core.NAMES:
        path = directory / name / f"pair-{block:04d}.pt"
        if path.exists():
            raise FileExistsError("Pair checkpoint pointer already exists")
        payload = {"run": RUN, "seed": core.SEED, "arm": name, "block": block,
                   "counts": counts, "identity": identity, "model_state": states[name],
                   "resume_authorized": False}
        pointer_sha = save_probe_checkpoint(path, payload)
        pointers[name] = {"path": str(path), "sha256": pointer_sha,
                          "tensor_count": len(states[name])}
    receipt = {"run": RUN, "seed": core.SEED, "block": block,
               "counts": counts, "identity": identity, "arms": pointers}
    atomic_json(receipt_path, receipt)
    return receipt


def verify_pair(directory: Path, receipt: dict, identity: dict) -> bool:
    if (receipt.get("run") != RUN or receipt.get("seed") != core.SEED
            or receipt.get("identity") != identity
            or receipt.get("block") not in range(1, 7)
            or set(receipt.get("arms", {})) != set(core.NAMES)):
        raise ValueError("Foreign or incomplete pair identity")
    block = receipt["block"]
    if _read(Path(directory) / f"pair-{block:02d}.json") != receipt:
        raise ValueError("Pair receipt changed")
    for name in core.NAMES:
        row = receipt["arms"][name]
        path = (Path(directory) / name / f"pair-{block:04d}.pt").resolve()
        if (Path(row["path"]).resolve() != path or sha(path) != row["sha256"]):
            raise ValueError("Pair pointer identity changed")
        state = load_probe_checkpoint(path)
        tensors = state["model_state"]
        if (state["run"] != RUN or state["seed"] != core.SEED
                or state["arm"] != name or state["block"] != block
                or state["counts"] != receipt["counts"]
                or state["identity"] != identity or state["resume_authorized"] is not False
                or len(tensors) != row["tensor_count"]
                or any(not bool(torch.isfinite(value).all()) for value in tensors.values())):
            raise ValueError("Pair checkpoint mismatch or nonfinite tensors")
    return True


def _source_paths(root: Path) -> tuple[Path, ...]:
    """Exact current code/test surface; the accepted older screen has its own seal."""
    return (*signal.source_paths(root),
            root / "docs/superpowers/plans/2026-10-21-ppo-first-multi-alt-offline-ab.md")


def _check_endpoint(endpoint: dict, days) -> None:
    expected = [day.instance_id for day in days]
    rows = endpoint.get("days")
    if (type(rows) is not list or [row.get("instance_id") for row in rows] != expected
            or any(row.get("complete") is not True
                   or row.get("blocked_candidate_count") != 0
                   or type(row.get("makespan")) not in (int, float)
                   or not math.isfinite(row["makespan"])
                   or not 0 <= row["makespan"] <= 720 + 1e-8
                   or type(row.get("total_tardiness")) not in (int, float)
                   or not math.isfinite(row["total_tardiness"])
                   or row["total_tardiness"] < 0
                   or type(row.get("actions")) is not list
                   or len(row["actions"]) != day.n_tasks
                   or any(type(pair) is not list or len(pair) != 2
                          or any(type(value) is not int or value < 0 for value in pair)
                          for pair in row["actions"])
                   or sorted(pair[1] for pair in row["actions"]) != list(range(day.n_tasks))
                   for row, day in zip(rows, days))
            or not math.isclose(sum(row["total_tardiness"] for row in rows),
                                endpoint.get("total_tardiness", float("nan")),
                                abs_tol=1e-7)):
        raise ValueError("Incomplete, unsafe or foreign greedy endpoint")


def _run_formal(root: Path, *, nonce: str, clock=time.time) -> None:
    """One owner and six irreversible atomic paired blocks; no final comparisons."""
    root = Path(root).resolve()
    output = root / "results" / RUN
    stage = root / "diagnostics" / RUN
    checkpoints = root / "checkpoints" / RUN
    identity = _read(stage / "owner_identity.json")
    if (identity.get("actual_pid") != os.getpid() or identity.get("nonce") != nonce
            or _read(stage / "owner.claim") !=
            {"actual_pid": os.getpid(), "nonce": nonce}
            or checkpoints.exists()):
        raise ValueError("Only the fresh claimed actual owner may run formal A/B")
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen A/B requires the existing CUDA device")
    torch.set_num_threads(2)
    stop = lambda: clock() >= NO_NEW_COMPUTE
    if stop():
        raise TimeoutError("Formal compute cutoff already reached")
    sources = _hashes(_source_paths(root))
    prepared = prepare_inputs(root, device="cuda")
    inputs = prepared["input_hashes"]
    if _hashes(map(Path, sources)) != sources or _hashes(map(Path, inputs)) != inputs:
        raise ValueError("Formal source/input changed before optimization")
    parent, schema = prepared["parent"], prepared["schema"]
    training, validation = prepared["training"], prepared["validation"]
    plan = core.episode_plan(training, core.SEED)
    if (len(plan) != 96 or any(plan.count(index) != 8 for index in range(12))
            or [day.instance_id for day in validation] !=
            [f"validation-{scale}-{index:03d}" for scale in (60, 80, 100)
             for index in range(2)]):
        raise ValueError("Frozen TRAIN/validation exposure differs")
    protocol = {"run": RUN, "seed": core.SEED, "epoch": EPOCH,
                "deadline": DEADLINE, "no_new_compute": NO_NEW_COMPUTE,
                "arms": list(core.NAMES), "plan": list(plan),
                "training_ids": [day.instance_id for day in training],
                "validation_ids": [day.instance_id for day in validation],
                "parent_sha256": signal.PARENT_SHA,
                "accepted_screen_sha256": SCREEN_REPORT_SHA,
                "source_sha256": sources, "input_sha256": inputs,
                "gamma": 1., "gae_lambda": 1., "first_actor_advantage_only": True,
                "four_complete_alternatives": True, "ect_filter_disabled": True,
                "test_days_read": False, "best_checkpoint_selection": False,
                "single_seed_only": True}
    atomic_json(output / "protocol.json", protocol)
    protocol_sha = sha(output / "protocol.json")
    atomic_json(stage / "source_gate.json", sources)
    atomic_json(stage / "input_gate.json", inputs)
    parent_weights = {key: value.detach().cpu().clone()
                      for key, value in parent.state_dict().items()}
    if (len(parent_weights) != 66
            or any(not bool(torch.isfinite(value).all()) for value in parent_weights.values())):
        raise ValueError("Frozen BC4 must have 66 finite tensors")
    pair_identity = {"protocol_sha256": protocol_sha,
                     "parent_sha256": signal.PARENT_SHA,
                     "source_gate_sha256": sha(stage / "source_gate.json"),
                     "input_gate_sha256": sha(stage / "input_gate.json")}
    with RunLock(output):
        arms = core.make_arms(parent, schema, stop)
        if any(len(arm["model"].state_dict()) != 66 or
               any(not torch.equal(value.detach().cpu(), parent_weights[key])
                   for key, value in arm["model"].state_dict().items())
               for arm in arms.values()):
            raise ValueError("Independent arms did not start at identical BC4")
        summary = _read(output / "summary.json")
        summary.update(status="training", training_started=True,
                       actual_pid=os.getpid(), nonce=nonce)
        atomic_json(output / "summary.json", summary)
        for block in range(1, 7):
            if stop():
                raise TimeoutError("Before fixed complete matched block")
            ordinal = (block - 1) * 16
            indices = plan[ordinal:ordinal + 16]
            result = core.train_block(arms, training, schema, indices,
                                      seed=core.SEED, ordinal=ordinal,
                                      should_stop=stop)
            for name in core.NAMES:
                rows = result[name]["rows"]
                if len(rows) != 16:
                    raise ValueError("Incomplete matched TRAIN branch rows")
                for index, row in zip(indices, rows):
                    validate_branch(row, training[index].instance_id)
                if (result[name]["counts"] != arms[name]["counts"]
                        or result[name]["transitions"] !=
                        sum(training[index].n_tasks for index in indices)):
                    raise ValueError("Matched block exposure or buffer differs")
            if arms["control"]["counts"] != arms["treatment"]["counts"]:
                raise ValueError("Unequal arm exposure")
            receipt = publish_pair(checkpoints, arms, block=block,
                                   identity=pair_identity,
                                   counts=list(arms["control"]["counts"]))
            verify_pair(checkpoints, receipt, pair_identity)
            block_path = output / f"block-{block:02d}.json"
            atomic_json(block_path, {"block": block, "indices": list(indices),
                                     "arms": result,
                                     "pair_receipt_sha256":
                                     sha(checkpoints / f"pair-{block:02d}.json")})
            atomic_json(output / "pair_commit.json", {"block": block,
                        "block_sha256": sha(block_path),
                        "pair_receipt_sha256":
                        sha(checkpoints / f"pair-{block:02d}.json")})
            summary = _read(output / "summary.json")
            summary["blocks_completed"] = block
            atomic_json(output / "summary.json", summary)
            print(f"matched_block={block}/6", flush=True)
        if any(arm["counts"] != [8] * 12 for arm in arms.values()):
            raise ValueError("Six blocks did not provide equal eightfold exposure")
        endpoints = core.evaluate_endpoints(parent, arms, training, validation,
                                            schema, stop)
        for split, days in (("train", training), ("validation", validation)):
            _check_endpoint(endpoints["initial"][split], days)
            for name in core.NAMES:
                _check_endpoint(endpoints["arms"][name][split], days)
        final_receipt = _read(checkpoints / "pair-06.json")
        verify_pair(checkpoints, final_receipt, pair_identity)
        for name in core.NAMES:
            saved = load_probe_checkpoint(
                checkpoints / name / "pair-0006.pt")["model_state"]
            if (len(saved) != 66
                    or any(not torch.equal(value.detach().cpu(), saved[key])
                           for key, value in arms[name]["model"].state_dict().items())):
                raise ValueError("Evaluated final model differs from committed weights")
        if (any(not torch.equal(value, parent.state_dict()[key].detach().cpu())
                for key, value in parent_weights.items())
                or _hashes(map(Path, sources)) != sources
                or _hashes(map(Path, inputs)) != inputs):
            raise ValueError("Frozen parent or source/input changed during formal run")
        atomic_json(output / "endpoints.json", endpoints)
        sealed_files = [output / "protocol.json", output / "endpoints.json",
                        output / "pair_commit.json",
                        *(output / f"block-{block:02d}.json" for block in range(1, 7)),
                        *(checkpoints / f"pair-{block:02d}.json" for block in range(1, 7)),
                        *checkpoints.rglob("*.pt")]
        receipt = {"run": RUN, "seed": core.SEED, "actual_pid": os.getpid(),
                   "nonce": nonce, "blocks_completed": 6,
                   "counts": {name: arms[name]["counts"] for name in core.NAMES},
                   "protocol_sha256": protocol_sha,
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


def publication_gate(summary: dict, budget: dict, owner_exit: dict, *,
                     observed_session: int, observed_pid: int,
                     observed_returncode: int, expected_nonce: str,
                     locks_clear: bool, owner_process_alive: bool,
                     now: float) -> bool:
    """A JSON terminal prediction cannot substitute for root-observed exit0."""
    if (type(observed_session) is not int or observed_session <= 0
            or type(observed_pid) is not int or observed_pid <= 0
            or type(observed_returncode) is not int or observed_returncode != 0
            or owner_exit != {"session_id": observed_session,
                              "actual_pid": observed_pid,
                              "returncode": 0, "nonce": expected_nonce}
            or locks_clear is not True or owner_process_alive is not False):
        raise ValueError("Matching actual owner exit0, nonce and cleared locks required")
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
        raise ValueError("Incomplete or active formal result cannot publish")
    elapsed = budget.get("elapsed_seconds")
    if (type(elapsed) not in (int, float) or not math.isfinite(elapsed)
            or elapsed < 0 or elapsed >= DEADLINE - EPOCH
            or not math.isfinite(now) or now < EPOCH
            or now + 600 >= DEADLINE):
        raise TimeoutError("Original continuous publication window exhausted")
    return True


def assess_endpoints(endpoints: dict) -> dict:
    """Predeclared paired screen; negative results remain negative evidence."""
    from experiments.ppo_progress_batch_probe_20261009 import (
        paired_comparison, screening_gate)
    expected = {"train": [f"train-{scale}-{index:03d}"
                          for scale in (60, 80, 100) for index in range(4)],
                "validation": [f"validation-{scale}-{index:03d}"
                               for scale in (60, 80, 100) for index in range(2)]}
    if set(endpoints) != {"initial", "arms"} or set(endpoints["arms"]) != set(core.NAMES):
        raise ValueError("Only frozen BC4 and two matched arm endpoints may compare")
    for split, ids in expected.items():
        days = [SimpleNamespace(instance_id=day_id, n_tasks=int(day_id.split("-")[1]))
                for day_id in ids]
        for model in (endpoints["initial"], *endpoints["arms"].values()):
            rows = model[split]["days"]
            if ([row["instance_id"] for row in rows] != ids
                    or any(row.get("complete") is not True
                           or row.get("blocked_candidate_count") != 0
                           or not 0 <= row.get("makespan", float("nan")) <= 720 + 1e-8
                           or not math.isfinite(row["total_tardiness"])
                           for row in rows)):
                raise ValueError("Foreign, unsafe or incomplete endpoint comparison")
            _check_endpoint(model[split], days)
    comparisons = {split: {name: paired_comparison(endpoints["arms"][name][split],
                                               endpoints["initial"][split])
                           for name in core.NAMES} for split in expected}
    treatment_vs_control = {split: paired_comparison(
        endpoints["arms"]["treatment"][split], endpoints["arms"]["control"][split])
        for split in expected}
    screening = {name: screening_gate(endpoints["arms"][name], endpoints["initial"])
                 for name in core.NAMES}
    passed = (screening["treatment"]["passed"]
              and all(treatment_vs_control[split]["delta_minutes"] < -1e-8
                      for split in expected))
    return {"comparisons_vs_BC4": comparisons,
            "treatment_vs_control": treatment_vs_control,
            "screening": screening, "predeclared_screen_passed": bool(passed),
            "single_seed_only": True, "test_evaluation": False,
            "pure_model_test_claim": False, "stable_gain_claim": False}


def _verify_evidence(root: Path, summary: dict, budget: dict, *,
                     observed_session: int, observed_pid: int,
                     observed_returncode: int,
                     expected_source_gate_sha256: str, now: float) -> dict:
    root = Path(root).resolve()
    stage, output, checkpoints = (root / folder / RUN
                                  for folder in ("diagnostics", "results", "checkpoints"))
    owner = _read(stage / "owner_identity.json")
    locks_clear = not any(path.exists() for path in
                          (stage / "owner.claim", output / "run.lock",
                           output / "run.lock.claim"))
    publication_gate(summary, budget, _read(stage / "owner_exit.json"),
                     observed_session=observed_session, observed_pid=observed_pid,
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
    files = receipt.get("files")
    expected_files = {str(path) for path in
                      (output / "protocol.json", output / "endpoints.json",
                       output / "pair_commit.json",
                       *(output / f"block-{block:02d}.json" for block in range(1, 7)),
                       *(checkpoints / f"pair-{block:02d}.json" for block in range(1, 7)),
                       *checkpoints.rglob("*.pt"))}
    if (type(files) is not dict or set(files) != expected_files
            or _hashes(map(Path, files)) != files):
        raise ValueError("Exact six-block output byte inventory differs")
    accept_screen(root)
    protocol_path = output / "protocol.json"
    protocol = _read(protocol_path)
    source_gate = _read(stage / "source_gate.json")
    input_gate = _read(stage / "input_gate.json")
    config = ExperimentConfig.load(root / "configs/train_day_v2.yaml")
    manifest = _read(config.processed_dir / "manifest.json")
    if (set(source_gate) != {str(path) for path in _source_paths(root)}
            or type(expected_source_gate_sha256) is not str
            or len(expected_source_gate_sha256) != 64
            or sha(stage / "source_gate.json") != expected_source_gate_sha256
            or set(input_gate) != {str(path) for path in formal_input_paths(root, config, manifest)}
            or _hashes(map(Path, source_gate)) != source_gate
            or _hashes(map(Path, input_gate)) != input_gate
            or len(input_gate) != 352
            or sha(stage / "source_gate.json") != receipt.get("source_gate_sha256")
            or sha(stage / "input_gate.json") != receipt.get("input_gate_sha256")
            or sha(protocol_path) != receipt.get("protocol_sha256")
            or protocol.get("source_sha256") != source_gate
            or protocol.get("input_sha256") != input_gate
            or protocol.get("parent_sha256") != signal.PARENT_SHA
            or protocol.get("accepted_screen_sha256") != SCREEN_REPORT_SHA
            or protocol.get("epoch") != EPOCH or protocol.get("deadline") != DEADLINE
            or protocol.get("seed") != core.SEED
            or protocol.get("test_days_read") is not False
            or protocol.get("ect_filter_disabled") is not True
            or protocol.get("best_checkpoint_selection") is not False):
        raise ValueError("Formal source, consumed input or protocol seal differs")
    train_ids = [f"train-{scale}-{index:03d}"
                 for scale in (60, 80, 100) for index in range(4)]
    validation_ids = [f"validation-{scale}-{index:03d}"
                      for scale in (60, 80, 100) for index in range(2)]
    import numpy as np
    # episode_plan uses one persistent generator, not two re-seeded generators.
    generator = np.random.default_rng(core.SEED)
    expected_plan = [int(index) for _ in range(2)
                     for index in generator.permutation(12) for _repeat in range(4)]
    if (protocol.get("training_ids") != train_ids
            or protocol.get("validation_ids") != validation_ids
            or protocol.get("plan") != expected_plan
            or protocol.get("arms") != list(core.NAMES)
            or protocol.get("gamma") != 1. or protocol.get("gae_lambda") != 1.
            or protocol.get("first_actor_advantage_only") is not True
            or protocol.get("four_complete_alternatives") is not True):
        raise ValueError("Frozen causal contrast or exposure plan differs")
    pair_identity = {"protocol_sha256": receipt["protocol_sha256"],
                     "parent_sha256": signal.PARENT_SHA,
                     "source_gate_sha256": receipt["source_gate_sha256"],
                     "input_gate_sha256": receipt["input_gate_sha256"]}
    if (len(list(checkpoints.glob("pair-??.json"))) != 6
            or len(list(output.glob("block-??.json"))) != 6):
        raise ValueError("Exactly six paired atomic receipts required")
    counts = [0] * 12
    compute_seconds = {name: 0. for name in core.NAMES}
    for block in range(1, 7):
        indices = expected_plan[(block - 1) * 16:block * 16]
        for index in indices:
            counts[index] += 1
        pair_path = checkpoints / f"pair-{block:02d}.json"
        pair = _read(pair_path)
        if pair.get("counts") != counts or pair.get("identity") != pair_identity:
            raise ValueError("Pair exposure/identity differs")
        verify_pair(checkpoints, pair, pair_identity)
        if any(pair["arms"][name]["tensor_count"] != 66 for name in core.NAMES):
            raise ValueError("Each paired model needs 66 finite tensors")
        row = _read(output / f"block-{block:02d}.json")
        if (row.get("block") != block or row.get("indices") != indices
                or row.get("pair_receipt_sha256") != sha(pair_path)
                or set(row.get("arms", {})) != set(core.NAMES)):
            raise ValueError("Matched block result differs from paired checkpoint")
        for name in core.NAMES:
            arm = row["arms"][name]
            if (arm.get("counts") != counts or len(arm.get("rows", [])) != 16
                    or arm.get("transitions") != sum(int(train_ids[index].split("-")[1])
                                                      for index in indices)):
                raise ValueError("Incomplete matched arm exposure")
            for index, branch in zip(indices, arm["rows"]):
                validate_branch(branch, train_ids[index])
            stats = arm.get("optimization", {})
            cost = arm.get("compute_seconds")
            if (not stats or any(type(value) not in (int, float)
                                 or not math.isfinite(value) for value in stats.values())
                    or stats.get("optimized_transitions", 0) <= 0
                    or stats.get("full_buffer_diagnostics_complete") != 1
                    or type(cost) not in (int, float) or not math.isfinite(cost)
                    or cost < 0):
                raise ValueError("Invalid real optimization coverage/KL evidence")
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
        days = [SimpleNamespace(instance_id=day_id, n_tasks=int(day_id.split("-")[1]))
                for day_id in ids]
        _check_endpoint(endpoints["initial"][split], days)
        for name in core.NAMES:
            _check_endpoint(endpoints["arms"][name][split], days)
    return {"endpoints": endpoints, "compute_seconds_by_arm": compute_seconds}


def finalize(root: Path, *, observed_session: int, observed_pid: int,
             observed_returncode: int, expected_source_gate_sha256: str,
             extra_reserve: float = 900.,
             clock=time.time) -> dict:
    """Root-only publication after tool-observed actual owner exit0."""
    root = Path(root).resolve()
    stage, output = root / "diagnostics" / RUN, root / "results" / RUN
    aggregate_path = output / "aggregate.json"
    temporary_aggregate = output / "aggregate.json.tmp"
    if aggregate_path.exists() or temporary_aggregate.exists():
        raise FileExistsError("Formal aggregate already attempted; no publication retry")
    claim = stage / "finalize.claim"
    fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "session": observed_session}, stream)
    published = False
    try:
        summary, budget = _read(output / "summary.json"), _read(stage / "budget.json")
        evidence = _verify_evidence(root, summary, budget,
                                     observed_session=observed_session,
                                     observed_pid=observed_pid,
                                     observed_returncode=observed_returncode,
                                     expected_source_gate_sha256=expected_source_gate_sha256,
                                     now=clock())
        aggregate = assess_endpoints(evidence["endpoints"])
        aggregate["compute_seconds_by_arm"] = evidence["compute_seconds_by_arm"]
        now = clock()
        reserve = max(600., float(extra_reserve))
        elapsed = max(float(budget["elapsed_seconds"]), now - EPOCH) + reserve
        if (not math.isfinite(reserve) or not math.isfinite(elapsed)
                or elapsed >= DEADLINE - EPOCH or now + reserve >= DEADLINE):
            raise TimeoutError("Original budget cannot contain verification/publication tail")
        atomic_json(aggregate_path, aggregate)
        summary.update(status="complete", complete=True,
                       owner_exit_verified=True, training_complete=True,
                       safety_verified=True, formal_data_modified=False,
                       aggregate_sha256=sha(aggregate_path),
                       aggregate=aggregate, observed_session=observed_session,
                       assessment="single_seed_short_ab_only",
                       elapsed_seconds=elapsed)
        budget.update(status="complete", complete=True, elapsed_seconds=elapsed)
        atomic_json(stage / "budget.json", budget)
        atomic_json(output / "summary.json", summary)
        if clock() - EPOCH >= elapsed or clock() >= DEADLINE:
            raise TimeoutError("Publication exceeded reserved original tail")
        if _read(claim) != {"pid": os.getpid(), "session": observed_session}:
            raise ValueError("Finalizer claim changed before publication")
        claim.unlink()
        if claim.exists():
            raise OSError("Finalizer claim remained after removal")
        published = True
        return {"complete": True, "predeclared_screen_passed":
                aggregate["predeclared_screen_passed"],
                "elapsed_seconds": elapsed}
    finally:
        if not published:
            for artifact in (aggregate_path, temporary_aggregate):
                if artifact.exists():
                    artifact.unlink()
        if not published and output.exists() and (output / "summary.json").exists():
            budget = _read(stage / "budget.json")
            if budget.get("session_start_utc") is None and budget.get("sessions") == 1:
                row = _read(output / "summary.json")
                row.pop("aggregate", None)
                row.pop("aggregate_sha256", None)
                row.update(status="failed_no_comparison", complete=False,
                           owner_exit_verified=False, safety_verified=False)
                budget.update(status="failed_closure", complete=False,
                              elapsed_seconds=max(float(budget["elapsed_seconds"]),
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
        raise FileExistsError("Formal stage is not a fresh single attempt")
    now = clock()
    if not math.isfinite(now) or now < EPOCH or now >= NO_NEW_COMPUTE - 600:
        raise TimeoutError("Insufficient original formal window or closure reserve")
    accept_screen(root)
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
        if owned and output.exists():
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
                raise ValueError("Formal owner claim changed during execution")
            claim_path.unlink()


def main(argv=None) -> int:
    """Expose only the one-shot owned worker; root publication stays separate."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("worker",))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    return run_owned(args.root)


if __name__ == "__main__":
    raise SystemExit(main())
