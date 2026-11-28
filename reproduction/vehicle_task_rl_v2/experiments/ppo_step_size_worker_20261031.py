"""Frozen scientific worker for a resumable, same-seed K5 learning-rate A/B."""

from pathlib import Path
import random
import math
import json
import os
import uuid
from collections import Counter

import numpy as np
import torch

from experiments import ppo_entropy_durable_journal_20261027 as journal
from experiments import ppo_fullpool_longrun_core_20261023 as core
from experiments import ppo_fullpool_longrun_20261024 as legacy
from experiments import ppo_step_size_adapter_20261031 as adapter


ARM_LR = {"control_lr3e5": 3e-5, "low_lr1e5": 1e-5}
RUN = "ppo_step_size_20261031"
SEED = 30103001


def resume_position(journal_folder: Path, *, run: str,
                    schedule: tuple[int, ...]) -> int:
    """Return the first uncommitted update in the fixed schedule."""
    record = journal.load_committed(
        journal_folder, expected_run=run, expected_schedule=schedule)
    return record["update"] + 1


def restore_rng(state: dict) -> None:
    """Restore all generators after constructing and loading the model."""
    random.setstate(state["python_rng_state"])
    np.random.set_state(state["numpy_rng_state"])
    torch.random.set_rng_state(state["torch_rng_state"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])


def make_arm(parent, schema, arm: str, should_stop=lambda: False) -> dict:
    if arm not in ARM_LR:
        raise ValueError("Only the two frozen learning-rate arms are allowed")
    state = adapter.make_arm(parent, schema, ARM_LR[arm], should_stop)
    if (state["ppo"].entropy_coefficient != 0.
            or state["ppo"].top_k != 5
            or state["learning_rate"] != ARM_LR[arm]
            or state["optimizer"].state):
        raise ValueError("Frozen fresh-Adam learning-rate PPO settings differ")
    return state


def run_update(arm_state, training, schema, indices, *, update: int,
               seed: int, should_stop, arm: str) -> dict:
    if (arm not in ARM_LR
            or arm_state.get("top_k") != 5
            or arm_state.get("learning_rate") != ARM_LR[arm]):
        raise ValueError("Frozen arm learning rate or K=5 differs before sampling")
    return adapter.run_update(
        arm_state, training, schema, indices, update=update, seed=seed, should_stop=should_stop)


def commit_training_update(
        journal_folder: Path, arm_state: dict, *, run: str,
        plan: tuple[int, ...], update: int, training, schema, should_stop,
        arm: str, update_fn=run_update) -> dict:
    """Run exactly one frozen complete-day PPO update, then commit it."""
    if (type(update) is not int or not 1 <= update <= 100
            or type(plan) is not tuple or len(plan) < update * 16
            or should_stop()):
        raise ValueError("Frozen complete update window required")
    previous = journal.load_committed(
        journal_folder, expected_run=run, expected_schedule=plan)
    if previous["update"] != update - 1:
        raise ValueError("Cannot repeat or skip a committed PPO update")
    indices = plan[(update - 1) * 16:update * 16]
    if (arm not in ARM_LR or arm_state.get("top_k") != 5
            or arm_state.get("learning_rate") != ARM_LR[arm]):
        raise ValueError("Frozen arm learning rate or K=5 differs before update")
    result = update_fn(
        arm_state, training, schema, indices, update=update,
        seed=SEED, should_stop=should_stop, arm=arm)
    if (type(result) is not dict or result.get("update") != update
            or result.get("complete_episodes") != 16
            or result.get("transitions") != sum(training[index].n_tasks
                                                for index in indices)
            or type(result.get("rows")) is not list):
        raise ValueError("Incomplete original 16-day PPO update")
    legacy.validate_original_rows(
        result["rows"], [training[index].instance_id for index in indices],
        [training[index].n_tasks for index in indices])
    optimization = result.get("optimization")
    if (type(optimization) is not dict
            or any(type(value) not in (int, float) or not math.isfinite(value)
                   for value in optimization.values())
            or optimization.get("optimized_transitions", 0) <= 0
            or not 0 < optimization.get("optimization_coverage", 0) <= 1
            or optimization.get("full_buffer_diagnostics_complete") != 1
            or should_stop()):
        raise ValueError("Incomplete or nonfinite frozen PPO optimization")
    delta = Counter(indices)
    exposure = [previous["exposure"][index] + delta[index]
                for index in range(300)]
    receipt = {**result, "run": run, "top_k": 5, "learning_rate": ARM_LR[arm], "indices": list(indices),
               "counts": exposure,
               "previous_sha256": previous["generation_sha256"]}
    return journal.commit_update(
        journal_folder, update=update,
        previous_sha256=previous["generation_sha256"], receipt=receipt,
        model_state=arm_state["model"].state_dict(),
        optimizer_state=arm_state["optimizer"].state_dict(),
        exposure=exposure)


def ensure_candidate(
        journal_folder: Path, candidates_dir: Path, *, parent, schema,
        selection, run: str, arm: str, plan: tuple[int, ...], update: int,
        should_stop, evaluate_fn=None) -> dict:
    """Bind a deterministic selection15 receipt to a reachable milestone."""
    if (arm not in ARM_LR or update not in core.CHECKPOINT_UPDATES
            or should_stop()):
        raise ValueError("Only a frozen selection milestone may be evaluated")
    if evaluate_fn is None:
        evaluate_fn = lambda model, days, schema, stop: adapter.evaluate(
            model, days, schema, should_stop=stop)
    expected_ids = [f"validation-{scale}-{index:03d}"
                    for scale in (60, 80, 100) for index in range(5)]
    if [getattr(day, "instance_id", None) for day in selection] != expected_ids:
        raise ValueError("Exactly the frozen selection15 is required")
    committed = journal.load_at_update(
        journal_folder, expected_run=run, expected_schedule=plan,
        update=update)
    candidate_path = Path(candidates_dir) / f"candidate-{update:04d}.json"
    if candidate_path.exists():
        candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
        if (type(candidate) is not dict or candidate.get("update") != update
                or candidate.get("checkpoint_generation_sha256")
                != committed["generation_sha256"]):
            raise ValueError("Sealed candidate generation differs")
        validated = legacy.candidate_receipt(
            update, candidate.get("endpoint"),
            committed["generation_sha256"])
        if candidate.get("selection_tardiness") != validated[
                "selection_tardiness"]:
            raise ValueError("Sealed candidate endpoint differs")
        return candidate
    latest = journal.load_committed(
        journal_folder, expected_run=run, expected_schedule=plan)
    try:
        state = make_arm(parent, schema, arm, should_stop)
        state["model"].load_state_dict(
            committed["state"]["model_state"], strict=True)
        endpoint = evaluate_fn(state["model"], selection, schema, should_stop)
        validated = legacy.candidate_receipt(
            update, endpoint, committed["generation_sha256"])
        if should_stop():
            raise TimeoutError("Selection evaluation exceeded frozen window")
        candidate = {
            "update": update,
            "selection_tardiness": validated["selection_tardiness"],
            "checkpoint_generation_sha256": committed["generation_sha256"],
            "endpoint": endpoint}
        candidate_path.parent.mkdir(parents=True, exist_ok=True)
        pending = candidate_path.parent / f"pending-{uuid.uuid4().hex}.tmp"
        payload = json.dumps(candidate, sort_keys=True, ensure_ascii=False,
                             allow_nan=False).encode("utf-8")
        with pending.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.rename(pending, candidate_path)
        return json.loads(payload)
    finally:
        restore_rng(latest["state"])


def choose_only_after_full(journal_folder: Path, candidates_dir: Path, *,
                           run: str, plan: tuple[int, ...]) -> dict:
    """Freeze selection only after all 100 complete updates are committed."""
    try:
        journal.verify_chain(journal_folder, expected_run=run,
                             expected_schedule=plan, through=100)
    except ValueError as error:
        raise ValueError("100 committed PPO updates required before selection") from error
    candidates, hashes = [], {}
    for update in core.CHECKPOINT_UPDATES:
        path = Path(candidates_dir) / f"candidate-{update:04d}.json"
        candidate = json.loads(path.read_text(encoding="utf-8"))
        if (type(candidate) is not dict
                or set(candidate) != {"update", "selection_tardiness",
                                      "checkpoint_generation_sha256", "endpoint"}
                or candidate["update"] != update):
            raise ValueError("Exactly six frozen selection candidates required")
        journal.load_at_update(
            journal_folder, expected_run=run, expected_schedule=plan,
            update=update,
            expected_sha256=candidate["checkpoint_generation_sha256"])
        verified = legacy.candidate_receipt(
            update, candidate["endpoint"],
            candidate["checkpoint_generation_sha256"])
        if verified["selection_tardiness"] != candidate["selection_tardiness"]:
            raise ValueError("Selection candidate endpoint differs")
        candidates.append(candidate)
        hashes[str(update)] = journal._sha(path)
    return {"update": core.choose_checkpoint(candidates),
            "candidate_sha256": hashes, "selection_only": True,
            "gate_evaluated": False}


def run_training_arm(
        folder: Path, *, arm: str, parent, schema, training, selection,
        plan: tuple[int, ...], should_stop,
        update_fn=run_update, evaluate_fn=None) -> dict:
    """Advance one frozen arm from its last committed update, never from an orphan."""
    if (arm not in ARM_LR or plan != core.schedule(SEED)
            or len(training) != 300 or len(selection) != 15):
        raise ValueError("Only the frozen learning-rate arm, schedule and days may train")
    if evaluate_fn is None:
        evaluate_fn = lambda model, days, schema, stop: adapter.evaluate(
            model, days, schema, should_stop=stop)
    folder = Path(folder)
    journal_folder = folder / "journal"
    candidates_dir = folder / "candidates"
    run = f"{RUN}/{arm}"
    if should_stop():
        raise TimeoutError("Frozen no-new-compute cutoff reached")
    state = make_arm(parent, schema, arm, should_stop)
    if not (journal_folder / "latest.json").exists():
        legacy.seed_runtime(SEED)
        counts = [0] * 300
        journal.commit_update(
            journal_folder, update=0, previous_sha256="0" * 64,
            receipt={"run": run, "top_k": 5, "learning_rate": ARM_LR[arm], "update": 0, "indices": [],
                     "counts": counts, "previous_sha256": "0" * 64},
            model_state=state["model"].state_dict(),
            optimizer_state=state["optimizer"].state_dict(), exposure=counts)
    latest = journal.load_committed(
        journal_folder, expected_run=run, expected_schedule=plan)
    state["model"].load_state_dict(latest["state"]["model_state"], strict=True)
    state["optimizer"].load_state_dict(latest["state"]["optimizer_state"])
    if (latest["receipt"].get("learning_rate") != ARM_LR[arm]
            or len(state["optimizer"].param_groups) != 1
            or state["optimizer"].param_groups[0]["lr"] != ARM_LR[arm]):
        raise ValueError("Committed learning rate differs from frozen arm")
    restore_rng(latest["state"])
    for milestone in core.CHECKPOINT_UPDATES:
        if milestone <= latest["update"]:
            ensure_candidate(
                journal_folder, candidates_dir, parent=parent,
                schema=schema, selection=selection, run=run, arm=arm,
                plan=plan, update=milestone, should_stop=should_stop,
                evaluate_fn=evaluate_fn)
    for update in range(latest["update"] + 1, 101):
        if should_stop():
            raise TimeoutError("Frozen no-new-compute cutoff reached")
        committed = commit_training_update(
            journal_folder, state, run=run, plan=plan, update=update,
            training=training, schema=schema, should_stop=should_stop,
            arm=arm,
            update_fn=update_fn)
        if update in core.CHECKPOINT_UPDATES:
            ensure_candidate(
                journal_folder, candidates_dir, parent=parent,
                schema=schema, selection=selection, run=run, arm=arm,
                plan=plan, update=update, should_stop=should_stop,
                evaluate_fn=evaluate_fn)
        if update % 5 == 0:
            print(f"{arm}: complete_updates={update}/100; "
                  f"generation={committed['generation_sha256'][:12]}", flush=True)
    return choose_only_after_full(
        journal_folder, candidates_dir, run=run, plan=plan)


def _publish_once(path: Path, value: dict) -> dict:
    """Keep a full receipt immutable across pure-evaluation restarts."""
    path = Path(path)
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         allow_nan=False, separators=(",", ":")).encode("utf-8")
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != value:
            raise ValueError("Existing immutable evaluation receipt differs")
        return existing
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.parent / f"pending-{uuid.uuid4().hex}.tmp"
    with pending.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.rename(pending, path)
    return json.loads(payload)


def finish_arm(folder: Path, *, arm: str, parent, schema, train30,
               selection, gate, plan: tuple[int, ...], choice: dict,
               should_stop, evaluate_fn=None) -> dict:
    """Freeze selection before touching the 30-day gate or train monitor."""
    folder = Path(folder)
    if (arm not in ARM_LR or type(choice) is not dict
            or choice.get("selection_only") is not True
            or choice.get("gate_evaluated") is not False
            or choice.get("update") not in core.CHECKPOINT_UPDATES
            or should_stop()):
        raise ValueError("Only a complete frozen selection may open the gate")
    if evaluate_fn is None:
        evaluate_fn = lambda model, days, schema, stop: adapter.evaluate(
            model, days, schema, should_stop=stop)
    chosen = choice["update"]
    stored = {}
    for update in (0, chosen):
        path = folder / "candidates" / f"candidate-{update:04d}.json"
        if journal._sha(path) != choice["candidate_sha256"].get(str(update)):
            raise ValueError("Selection candidate bytes differ")
        candidate = json.loads(path.read_text(encoding="utf-8"))
        legacy.candidate_receipt(
            update, candidate["endpoint"],
            candidate["checkpoint_generation_sha256"])
        stored[update] = candidate
    model_record = journal.load_at_update(
        folder / "journal", expected_run=f"{RUN}/{arm}",
        expected_schedule=plan, update=chosen,
        expected_sha256=stored[chosen]["checkpoint_generation_sha256"])
    selected = make_arm(parent, schema, arm, should_stop)["model"]
    selected.load_state_dict(model_record["state"]["model_state"], strict=True)
    _publish_once(folder / "selection_choice.json", choice)
    endpoints_path = folder / "endpoints.json"
    if endpoints_path.exists():
        endpoints = json.loads(endpoints_path.read_text(encoding="utf-8"))
    else:
        endpoints = {
            "baseline": {
                "selection15": stored[0]["endpoint"],
                "gate30": evaluate_fn(parent, gate, schema, should_stop),
                "train30": evaluate_fn(parent, train30, schema, should_stop)},
            "selected": {
                "selection15": stored[chosen]["endpoint"],
                "gate30": evaluate_fn(selected, gate, schema, should_stop),
                "train30": evaluate_fn(selected, train30, schema, should_stop)}}
    screen = legacy.screen_from_endpoints(chosen, endpoints)
    if should_stop():
        raise TimeoutError("Gate or train evaluation exceeded frozen window")
    _publish_once(endpoints_path, endpoints)
    _publish_once(folder / "screen_pending.json", screen)
    return screen

