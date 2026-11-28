"""One-shot unguarded BC4 PPO A/B; only first-state actor credit differs."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments import ppo_progress_batch_probe_20261009 as old
from experiments.critic_probe.runner import atomic_json
from experiments.critic_probe.trajectory import REWARD_SCALE, load_frozen_parent, sha
from experiments.ppo_paired_advantage_20261013 import (
    RUN, EPOCH, DEADLINE, NO_NEW_COMPUTE, PARENT_SHA, SEED,
    paired_rollout, select_train_panel,
)
from experiments.ppo_progress_kernel_20261009 import ProgressPPO
from vehicle_task_rl.algorithms.ppo import RolloutBuffer
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template
from vehicle_task_rl.synthetic.day_audit import load_day_instances
from vehicle_task_rl.training.day_entrypoint import RunLock


NAMES = ("control", "treatment")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _hashes(paths):
    return {str(Path(p)): sha(p) for p in paths}


def _unguarded_env():
    return VehicleTaskEnv(balance_lambda=0, reward_scale_min=REWARD_SCALE,
                          day_horizon_min=None)


def collect_paired_days(model, bank, schema, indices=None, *, seed, ordinal, arm,
                        should_stop=lambda: False):
    if arm not in NAMES or not bank or type(seed) is not int or type(ordinal) is not int:
        raise ValueError("Frozen paired collection identity required")
    if indices is None:
        indices = tuple(range(len(bank)))
    if not indices or any(type(i) is not int or not 0 <= i < len(bank) for i in indices):
        raise ValueError("Complete TRAIN indices required")
    buffer, rows = RolloutBuffer(), []
    for offset, index in enumerate(indices):
        if should_stop():
            raise TimeoutError("Before complete TRAIN trajectory")
        day = bank[index]
        row = paired_rollout(model, day, schema,
                             seed=seed + 100000 + ordinal + offset,
                             buffer=buffer, should_stop=should_stop)
        row = {**row, "total_tardiness": row["original_tardiness"],
               "makespan": row["original_makespan"],
               "actions": row["original_actions"]}
        rows.append(row)
    if (len(buffer) != sum(bank[i].n_tasks for i in indices)
            or sum(entry.done for entry in buffer.entries) != len(indices)):
        raise ValueError("Incomplete on-policy original paths")
    buffer.finish(1., 1.)
    if arm == "treatment":
        offset = 0
        for index, row in zip(indices, rows):
            buffer.advantages[offset] = row["raw_advantage"]
            offset += bank[index].n_tasks
    if not np.isfinite(buffer.advantages).all() or not np.isfinite(buffer.returns).all():
        raise FloatingPointError("Nonfinite paired PPO buffer")
    return buffer, rows


def make_arms(parent, schema, should_stop=lambda: False):
    arms = {}
    for name in NAMES:
        model = copy.deepcopy(parent)
        for parameter in model.parameters():
            parameter.requires_grad_(True)
            parameter.grad = None
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
        ppo = ProgressPPO(model, optimizer, schema, order_mode="random", top_k=5,
                          clip_ratio=.2, entropy_coefficient=.01,
                          value_coefficient=.5, max_grad_norm=.5, epochs=4,
                          minibatch_size=32, action_time_features=True,
                          target_kl=.02, full_buffer_diagnostics=True,
                          should_stop=should_stop)
        arms[name] = {"model": model, "optimizer": optimizer,
                      "ppo": ppo, "counts": [0] * 12}
    return arms


def evaluate_unguarded(model, days, schema, should_stop=lambda: False):
    if not days or any(day.split == DatasetSplit.TEST for day in days):
        raise ValueError("No TEST or empty evaluation")
    mode = model.training
    model.eval()
    results = []
    try:
        for day in days:
            env = _unguarded_env()
            observation = env.reset(day)
            template = build_state_graph_template(day, schema)
            total, actions = 0., []
            for _ in range(day.n_tasks):
                if should_stop():
                    raise TimeoutError("Incomplete greedy evaluation")
                graph = build_state_graph(day, observation, schema, 5,
                                          template=template, action_time_features=True)
                if not np.array_equal(graph.action_pairs, env.feasible_actions()):
                    raise ValueError("Unguarded evaluation support changed")
                with torch.no_grad():
                    output = model.act(graph.to(next(model.parameters()).device),
                                       deterministic=True)
                observation, reward, done, _ = env.step(output.action_index)
                total += reward
                actions.append(list(output.action_pair))
            metrics = asdict(compute_metrics(env))
            if (not done or env.remaining_mask.any() or metrics["makespan"] > 720 + 1e-8
                    or len(actions) != day.n_tasks or env.blocked_candidate_count != 0
                    or not math.isclose(-total * REWARD_SCALE,
                                        metrics["total_tardiness"], abs_tol=1e-7)):
                raise ValueError("Unguarded greedy endpoint incomplete, >720 or inconsistent")
            results.append({"instance_id": day.instance_id, **metrics, "actions": actions,
                            "complete": True,
                            "blocked_candidate_count": env.blocked_candidate_count})
        return {"days": results,
                "total_tardiness": sum(row["total_tardiness"] for row in results)}
    finally:
        model.train(mode)


def publication_gate(summary, *, observed_pid, owner_pid, observed_returncode,
                     locks_clear, elapsed, now):
    if (type(observed_pid) is not int or observed_pid <= 0 or observed_pid != owner_pid
            or type(observed_returncode) is not int or observed_returncode != 0
            or locks_clear is not True):
        raise ValueError("Actual matching worker exit0 and clear locks required")
    if not math.isfinite(now) or now >= DEADLINE or now < EPOCH or not math.isfinite(elapsed):
        raise TimeoutError("Original continuous publication window exhausted")
    if max(elapsed, now - EPOCH) >= 21600:
        raise TimeoutError("Original six-hour stage budget exhausted")
    if (summary.get("status") != "verified_pending_exit"
            or summary.get("complete") is not False
            or summary.get("training_complete") is not True
            or summary.get("safety_verified") is not True
            or summary.get("formal_data_modified") is not False
            or summary.get("blocks_completed") != 6):
        raise ValueError("Only complete safe pending paired worker may publish")
    return True


@contextmanager
def _scoped_old_pair_runtime(evidence=None):
    def collect_with_evidence(*args, **kwargs):
        buffer, rows = collect_paired_days(*args, **kwargs)
        if evidence is not None:
            evidence[kwargs["arm"]].extend(rows)
        return buffer, rows

    values = dict(RUN=RUN, SEEDS=(SEED,), NAMES=NAMES,
                  BATCHES={name: 16 for name in NAMES},
                  LAMBDAS={name: 1. for name in NAMES},
                  make_arms=make_arms, collect_days=collect_with_evidence)
    prior = {key: getattr(old, key) for key in values}
    try:
        for key, value in values.items():
            setattr(old, key, value)
        yield
    finally:
        for key, value in prior.items():
            setattr(old, key, value)


def _source_paths(root):
    original = _read(root / "diagnostics" / RUN / "source_gate.json")
    return [*map(Path, original), root / "experiments/ppo_paired_advantage_run_20261013.py",
            root / "tests/day/test_ppo_paired_advantage_run_20261013.py",
            root / "tests/day/test_ppo_paired_advantage_lifecycle_20261013.py",
            root / "experiments/ppo_progress_batch_probe_20261009.py",
            root / "experiments/ppo_progress_kernel_20261009.py"]


def _paired_signal_summary(seed_output, name):
    rows = []
    for block in range(1, 7):
        evidence = _read(seed_output / f"signal-{block:02d}.json")
        if set(evidence) != set(NAMES) or len(evidence[name]) != 16:
            raise ValueError("Incomplete formal paired evidence")
        rows.extend(evidence[name])
    if (len(rows) != 96 or any(not row["original_complete"] or
                            not row["alternative_complete"] or
                            row["original_makespan"] > 720 + 1e-8 or
                            row["alternative_makespan"] > 720 + 1e-8 or
                            row["filtered_candidates"] != 0 for row in rows)):
        raise ValueError("Unsafe formal paired evidence")
    signals = np.asarray([row["raw_advantage"] for row in rows], dtype=np.float64)
    if not np.isfinite(signals).all():
        raise FloatingPointError("Nonfinite formal paired signal")
    return {"pairs": len(rows),
            "equal_first_action": sum(row["original_action"] == row["alternative_action"]
                                      for row in rows),
            "nonzero_pairs": int(np.count_nonzero(np.abs(signals) > 1e-8)),
            "signal_variance": float(np.var(signals))}


def _fail_closed(output, stage, error):
    """Conservatively account for an owned, terminal attempt; never compare it."""
    budget_path = stage / "budget.json"
    budget = _read(budget_path) if budget_path.exists() else {
        "epoch": EPOCH, "deadline": DEADLINE, "limit_seconds": 21600,
        "sessions": 1, "elapsed_seconds": 0.,
    }
    budget.update(elapsed_seconds=max(float(budget.get("elapsed_seconds", 0.)),
                                      time.time() - EPOCH) + 5,
                  session_start_utc=None, owner_pid=None, complete=False,
                  status="failed")
    atomic_json(budget_path, budget)
    summary_path = output / "summary.json"
    summary = _read(summary_path) if summary_path.exists() else {}
    summary.pop("aggregate", None)
    summary.update(status="failed_no_comparison", complete=False,
                   training_complete=False, safety_verified=False,
                   owner_exit_verified=False, formal_data_modified=False,
                   error=f"{type(error).__name__}: {error}")
    atomic_json(summary_path, summary)


def worker(root):
    root = Path(root).resolve()
    output = root / "results" / RUN
    claim = output / "formal.claim"
    fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "epoch": EPOCH}, stream)
    fresh_attempt, result, error = False, None, None
    try:
        summary = _read(output / "summary.json")
        if (summary.get("status") != "gate_passed" or
                summary.get("training_started") is not False or
                summary.get("complete") is not False):
            raise FileExistsError("Formal stage already attempted or completed")
        fresh_attempt = True
        result = _worker_owned(root)
    except BaseException as caught:
        error = caught
    try:
        identity = _read(claim) if claim.exists() else None
        if identity == {"pid": os.getpid(), "epoch": EPOCH}:
            claim.unlink()
        else:
            raise ValueError("Formal attempt claim identity changed")
    except BaseException as cleanup_error:
        if error is None:
            error = cleanup_error
    if error is not None:
        if fresh_attempt:
            _fail_closed(output, root / "diagnostics" / RUN, error)
        raise error
    return result


def _worker_owned(root):
    root = Path(root).resolve()
    output = root / "results" / RUN
    stage = root / "diagnostics" / RUN
    checkpoints = root / "checkpoints" / RUN / str(SEED)
    summary = _read(output / "summary.json")
    gate = _read(output / "gate_report.json")
    from experiments.ppo_paired_advantage_20261013 import gate_launch_allowed
    gate_launch_allowed(gate, now=time.time())
    if (summary.get("status") != "gate_passed" or summary.get("training_started") is not False
            or checkpoints.exists() or (output / "protocol.json").exists()):
        raise FileExistsError("One fresh conditional short A/B only")
    if sha(output / "gate_report.json") != summary["gate_report_sha256"]:
        raise ValueError("TRAIN gate seal changed")
    if (_hashes(map(Path, gate["source_sha256"])) != gate["source_sha256"]
            or _hashes(map(Path, gate["input_sha256"])) != gate["input_sha256"]):
        raise ValueError("TRAIN gate source/input changed")
    source_hashes = _hashes(_source_paths(root))
    cfg = ExperimentConfig.load(root / "configs/train_day_v2.yaml")
    train = select_train_panel(load_day_instances(cfg.processed_dir, "train"))
    _, validation = old.select_pools(train, load_day_instances(cfg.processed_dir, "validation"))
    manifest = _read(cfg.processed_dir / "manifest.json")
    records = {row["instance_id"]: row for row in manifest["records"]}
    val_paths = [cfg.processed_dir / records[day.instance_id]["instance_path"]
                 for day in validation]
    val_hashes = _hashes(val_paths)
    if DEADLINE - time.time() < 7200:
        raise TimeoutError("Insufficient original window for one complete A/B and tail")
    with _scoped_old_pair_runtime():
        plan = tuple(old.episode_plan(train, SEED))
    protocol = {"run": RUN, "epoch": EPOCH, "deadline": DEADLINE,
                "no_new_compute": NO_NEW_COMPUTE, "seed": SEED,
                "arms": list(NAMES), "training_ids": [day.instance_id for day in train],
                "validation_ids": [day.instance_id for day in validation],
                "episode_plan": list(plan), "gate_sha256": sha(output / "gate_report.json"),
                "parent_sha256": PARENT_SHA, "gamma": 1., "gae_lambda": 1.,
                "first_state_only": True, "ect_filter_disabled": True,
                "test_days_read": False, "best_checkpoint_selection": False,
                "single_seed_only": True}
    atomic_json(output / "protocol.json", protocol)
    atomic_json(stage / "formal_source_gate.json", source_hashes)
    atomic_json(stage / "validation_input_gate.json", val_hashes)
    budget = {"epoch": EPOCH, "deadline": DEADLINE, "limit_seconds": 21600,
              "elapsed_seconds": time.time() - EPOCH, "session_start_utc": time.time(),
              "sessions": 1, "owner_pid": os.getpid(), "reserve_seconds": 1200,
              "complete": False, "status": "running"}
    atomic_json(stage / "budget.json", budget)
    atomic_json(stage / "worker_identity.json",
                {"actual_pid": os.getpid(), "started_utc": time.time()})
    summary.update(status="worker_running", training_started=True,
                   actual_pid=os.getpid(), complete=False)
    atomic_json(output / "summary.json", summary)
    completed = 0
    try:
        with RunLock(output):
            torch.set_num_threads(2)
            if not torch.cuda.is_available():
                raise RuntimeError("Frozen CUDA comparison requires available GPU")
            model, schema, _ = load_frozen_parent(cfg,
                cfg.checkpoints_dir / "best_validation.pt", PARENT_SHA, "cuda")
            parent_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if len(parent_weights) != 66:
                raise ValueError("Finite 66-tensor BC4 required")
            stop = lambda: time.time() >= NO_NEW_COMPUTE
            initial = {"train": evaluate_unguarded(model, train, schema, stop),
                       "validation": evaluate_unguarded(model, validation, schema, stop)}
            identity = {"protocol_sha256": sha(output / "protocol.json"),
                        "source_hashes": source_hashes,
                        "gate_sha256": sha(output / "gate_report.json"),
                        "validation_input_hashes": val_hashes}
            seed_output = output / str(SEED)
            evidence = {name: [] for name in NAMES}
            with _scoped_old_pair_runtime(evidence):
                arms = make_arms(model, schema, stop)
                old.publish_pair(seed_output, checkpoints, arms, 0, SEED, identity)
                optimization = {name: {"updates": 0, "optimized_transitions": 0,
                                       "unique_optimized_transitions": 0,
                                       "ppo_minibatches": 0, "kl_early_stops": 0}
                                for name in NAMES}
                for block, indices in enumerate(old.group_plan(plan, 16), 1):
                    if stop():
                        raise TimeoutError("Before matched 16-day block")
                    for rows in evidence.values():
                        rows.clear()
                    result = old.train_block(arms, train, schema, indices, seed=SEED,
                                             ordinal=(block - 1) * 16,
                                             should_stop=stop)
                    if result is None:
                        raise TimeoutError("Uncommitted pair rolled back")
                    if any(len(evidence[name]) != 16 or
                           [row["original_tardiness"] for row in evidence[name]] !=
                           result[name]["rollout_tardiness"] for name in NAMES):
                        raise ValueError("Paired evidence differs from actual PPO buffer")
                    old.publish_pair(seed_output, checkpoints, arms, block, SEED, identity)
                    completed = block
                    atomic_json(seed_output / f"signal-{block:02d}.json", evidence)
                    for name in NAMES:
                        opt = result[name]["optimization"][0]
                        totals = optimization[name]
                        totals["updates"] += 1
                        for key in ("optimized_transitions", "unique_optimized_transitions",
                                    "ppo_minibatches"):
                            totals[key] += int(opt[key])
                        totals["kl_early_stops"] += int(opt["kl_early_stop"])
                    atomic_json(seed_output / f"block-{block:02d}.json", result)
                    row = _read(output / "summary.json")
                    row["blocks_completed"] = block
                    atomic_json(output / "summary.json", row)
                    print(f"matched_block {block}/6 elapsed={time.time()-EPOCH:.1f}", flush=True)
                if any(arm["counts"] != [8] * 12 for arm in arms.values()):
                    raise ValueError("Matched TRAIN exposure incomplete")
                endpoints = {name: {"train": evaluate_unguarded(arm["model"], train, schema, stop),
                                    "validation": evaluate_unguarded(arm["model"], validation, schema, stop),
                                    "counts": arm["counts"], "optimization": optimization[name]}
                             for name, arm in arms.items()}
                final = old.load_pair(seed_output, checkpoints, SEED, identity)
                for name, arm in arms.items():
                    if any(not torch.equal(t.detach().cpu(), final[name]["model_state"][k].cpu())
                           for k, t in arm["model"].state_dict().items()):
                        raise ValueError("Final evaluated weights differ from committed checkpoint")
            if any(not torch.equal(value, model.state_dict()[key])
                   for key, value in parent_weights.items()):
                raise ValueError("Frozen BC4 weights changed")
            if (_hashes(_source_paths(root)) != source_hashes
                    or _hashes(map(Path, gate["source_sha256"])) != gate["source_sha256"]
                    or _hashes(map(Path, gate["input_sha256"])) != gate["input_sha256"]
                    or _hashes(val_paths) != val_hashes):
                raise ValueError("Formal old/new source or input changed")
            report = {"seed": SEED, "blocks_completed": 6, "initial": initial,
                      "arms": endpoints, "identity": identity,
                      "paired_signal": {
                          name: _paired_signal_summary(seed_output, name)
                          for name in NAMES},
                      "training_complete": True, "test_days_read": False,
                      "ect_filter_disabled": True}
            atomic_json(output / "gain_report.json", report)
            sealed_paths = [output / "gain_report.json", output / "protocol.json",
                            output / "gate_report.json", seed_output / "pair_commit.json",
                            *seed_output.glob("block-*.json"),
                            *seed_output.glob("signal-*.json"), *checkpoints.rglob("*.pt")]
            receipt = {"owner_pid": os.getpid(), "blocks_completed": 6,
                       "counts": {name: endpoints[name]["counts"] for name in NAMES},
                       "files": _hashes(sealed_paths), "source_hashes": source_hashes,
                       "old_source_hashes": gate["source_sha256"],
                       "input_hashes": gate["input_sha256"],
                       "validation_hashes": val_hashes,
                       "parent_finite66": True, "final_finite66": True,
                       "test_days_read": False, "ect_filter_disabled": True}
            atomic_json(output / "verification_receipt.json", receipt)
            row = _read(output / "summary.json")
            row.update(status="verified_pending_exit", complete=False,
                       training_complete=True, safety_verified=True,
                       formal_data_modified=False, blocks_completed=6,
                       receipt_sha256=sha(output / "verification_receipt.json"),
                       owner_pid=os.getpid(), test_days_read=False)
            atomic_json(output / "summary.json", row)
        return 0
    except BaseException as error:
        row = _read(output / "summary.json")
        row.pop("aggregate", None)
        row.update(status="failed_no_comparison", complete=False,
                   training_complete=False, safety_verified=False,
                   blocks_completed=completed,
                   error=f"{type(error).__name__}: {error}")
        atomic_json(output / "summary.json", row)
        raise
    finally:
        budget = _read(stage / "budget.json")
        budget.update(elapsed_seconds=max(budget["elapsed_seconds"],
                                          time.time() - EPOCH) + 5,
                      session_start_utc=None, owner_pid=None,
                      status="pending_worker_exit" if completed == 6 else "failed")
        atomic_json(stage / "budget.json", budget)


def _verify_final_report(report):
    if report.get("test_days_read") is not False or report.get("ect_filter_disabled") is not True:
        raise ValueError("Formal report used TEST or guarded action support")
    for split, expected in (("train", 12), ("validation", 6)):
        baseline = report["initial"][split]
        baseline_ids = [row["instance_id"] for row in baseline["days"]]
        if (len(baseline_ids) != expected or len(set(baseline_ids)) != expected
                or any(not instance_id.startswith("train-" if split == "train" else "validation-")
                       for instance_id in baseline_ids)):
            raise ValueError("Formal endpoint identity differs")
        for endpoint in (baseline, *(report["arms"][name][split] for name in NAMES)):
            rows = endpoint["days"]
            if ([row["instance_id"] for row in rows] != baseline_ids
                    or any(row.get("complete") is not True or
                           row.get("blocked_candidate_count") != 0 or
                           not math.isfinite(row["total_tardiness"]) or
                           not math.isfinite(row["makespan"]) or
                           row["makespan"] > 720 + 1e-8 for row in rows)
                    or not math.isclose(sum(row["total_tardiness"] for row in rows),
                                        endpoint["total_tardiness"], abs_tol=1e-7)):
                raise ValueError("Incomplete, guarded, nonfinite or >720 formal endpoint")
    for name in NAMES:
        signal = report["paired_signal"][name]
        if (signal["pairs"] != 96 or
                not 0 <= signal["equal_first_action"] <= 96 or
                not 0 <= signal["nonzero_pairs"] <= 96 or
                not math.isfinite(signal["signal_variance"]) or
                signal["signal_variance"] < 0):
            raise ValueError("Incomplete formal paired-signal report")


def finalize(root, *, observed_session, observed_pid, observed_returncode):
    root = Path(root).resolve()
    output = root / "results" / RUN
    stage = root / "diagnostics" / RUN
    claim = output / "finalize.claim"
    fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "epoch": EPOCH}, stream)
    prior_status, result, error = None, None, None
    try:
        prior_status = _read(output / "summary.json").get("status")
        result = _finalize_verified(root, observed_session=observed_session,
                                    observed_pid=observed_pid,
                                    observed_returncode=observed_returncode)
    except BaseException as caught:
        error = caught
    try:
        identity = _read(claim) if claim.exists() else None
        if identity == {"pid": os.getpid(), "epoch": EPOCH}:
            claim.unlink()
        else:
            raise ValueError("Finalizer claim identity changed")
    except BaseException as cleanup_error:
        if error is None:
            error = cleanup_error
    if error is not None:
        budget_path = stage / "budget.json"
        locks_clear = not any((output / name).exists() for name in
                              ("run.lock", "run.lock.claim", "formal.claim"))
        if (prior_status == "verified_pending_exit" and budget_path.exists() and
                _read(budget_path).get("session_start_utc") is None and locks_clear):
            _fail_closed(output, stage, error)
        raise error
    return result


def _finalize_verified(root, *, observed_session, observed_pid, observed_returncode):
    root = Path(root).resolve()
    output = root / "results" / RUN
    stage = root / "diagnostics" / RUN
    summary = _read(output / "summary.json")
    budget = _read(stage / "budget.json")
    receipt = _read(output / "verification_receipt.json")
    locks_clear = not any((output / name).exists() for name in
                          ("run.lock", "run.lock.claim", "formal.claim"))
    publication_gate(summary, observed_pid=observed_pid,
                     owner_pid=receipt["owner_pid"],
                     observed_returncode=observed_returncode,
                     locks_clear=locks_clear,
                     elapsed=budget["elapsed_seconds"], now=time.time())
    if (type(observed_session) is not int or observed_session <= 0
            or budget["session_start_utc"] is not None or budget["sessions"] != 1
            or _read(stage / "worker_identity.json")["actual_pid"] != observed_pid
            or receipt["counts"] != {name: [8] * 12 for name in NAMES}
            or receipt["blocks_completed"] != 6 or receipt["test_days_read"] is not False
            or receipt["ect_filter_disabled"] is not True
            or receipt["parent_finite66"] is not True
            or receipt["final_finite66"] is not True
            or sha(output / "verification_receipt.json") != summary["receipt_sha256"]):
        raise ValueError("Original complete worker/ledger receipt identity differs")
    if (_hashes(map(Path, receipt["files"])) != receipt["files"]
            or _hashes(map(Path, receipt["source_hashes"])) != receipt["source_hashes"]
            or _hashes(map(Path, receipt["old_source_hashes"])) != receipt["old_source_hashes"]
            or _hashes(map(Path, receipt["input_hashes"])) != receipt["input_hashes"]
            or _hashes(map(Path, receipt["validation_hashes"])) != receipt["validation_hashes"]):
        raise ValueError("Sealed old/new source, input, checkpoint or report changed")
    if time.time() + 600 >= DEADLINE:
        raise TimeoutError("Insufficient original publication tail")
    report = _read(output / "gain_report.json")
    _verify_final_report(report)
    from experiments.ppo_progress_batch_probe_20261009 import paired_comparison, screening_gate
    comparisons = {split: {name: paired_comparison(report["arms"][name][split],
                                                report["initial"][split]) for name in NAMES}
                   for split in ("train", "validation")}
    vs_control = {split: paired_comparison(report["arms"]["treatment"][split],
                                            report["arms"]["control"][split])
                  for split in ("train", "validation")}
    screening = {name: screening_gate(report["arms"][name], report["initial"])
                 for name in NAMES}
    treatment_better_control = all(vs_control[split]["delta_minutes"] < -1e-8
                                   for split in ("train", "validation"))
    aggregate = {"comparisons": comparisons, "treatment_vs_control": vs_control,
                 "screening": screening,
                 "predeclared_screen_passed": bool(screening["treatment"]["passed"]
                                                 and treatment_better_control),
                 "single_seed_only": True, "test_evaluation": False,
                 "stable_gain_claim": False, "causal_failure_explanation_proven": False,
                 "pure_model_generalization_claim": False}
    elapsed = max(budget["elapsed_seconds"], time.time() - EPOCH) + 60
    if elapsed >= 21600 or time.time() + 60 >= DEADLINE:
        raise TimeoutError("Root publication budget exhausted")
    budget.update(elapsed_seconds=elapsed, complete=True, status="complete")
    atomic_json(stage / "budget.json", budget)
    summary.update(status="complete", complete=True, owner_exit_verified=True,
                   training_complete=True, safety_verified=True,
                   assessment="single_seed_short_ab", aggregate=aggregate,
                   observed_session=observed_session,
                   elapsed_seconds=elapsed)
    atomic_json(output / "summary.json", summary)
    if time.time() - EPOCH + 5 > elapsed or time.time() >= DEADLINE:
        raise TimeoutError("Root publication overran reserved tail")
    return {"complete": True, "elapsed_seconds": elapsed,
            "predeclared_screen_passed": aggregate["predeclared_screen_passed"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("worker", "finalize"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--session", type=int)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--returncode", type=int)
    args = parser.parse_args()
    if args.mode == "worker":
        raise SystemExit(worker(args.root))
    print(json.dumps(finalize(args.root, observed_session=args.session,
                              observed_pid=args.pid,
                              observed_returncode=args.returncode)))
