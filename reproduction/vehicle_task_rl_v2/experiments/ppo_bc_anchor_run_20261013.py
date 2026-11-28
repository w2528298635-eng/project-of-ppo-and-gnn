"""One-shot paired BC-anchor PPO training with a short, auditable closure.

This reuses the already tested paired on-policy collection and checkpoint
machinery. It neither edits nor resumes its historical experiments.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments import ppo_actor_baseline_gain_20261010 as gain
from experiments import ppo_bc_anchor_20261013 as anchor
from experiments.critic_probe.trajectory import REWARD_SCALE, sha
from experiments.ppo_update_attribution import lifecycle as lifecycle
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.synthetic.day_audit import load_day_instances
from experiments.tiny_overfit_probe_20261006 import new_env


def _read(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _paths(root: Path) -> list[Path]:
    return sorted(set([*anchor.source_paths(root),
                       root / "experiments/ppo_bc_anchor_run_20261013.py",
                       root / "diagnostics/ppo_bc_anchor_20261013/protocol_frozen.json"]))


def guard_filter_counts(endpoint: dict, days: list) -> dict[str, int]:
    """Replay recorded actions; count candidate filtering once per state."""
    records = endpoint.get("days")
    if (not isinstance(records, list) or len(records) != len(days)
            or [row.get("instance_id") for row in records] != [day.instance_id for day in days]):
        raise ValueError("Frozen complete-day endpoint identity required")
    total_filtered = total_states = states_with_filter = 0
    for row, day in zip(records, days):
        if day.split == DatasetSplit.TEST or row.get("complete") is not True:
            raise ValueError("No TEST or incomplete endpoint in guard audit")
        env = new_env()
        env.reset(day)
        actions = row.get("actions")
        if (not isinstance(actions, list) or len(actions) != day.n_tasks
                or sorted(int(pair[1]) for pair in actions) != list(range(day.n_tasks))):
            raise ValueError("Complete unique-task action list required")
        total_reward = 0.
        for pair in actions:
            if len(pair) != 2 or any(type(x) is not int for x in pair):
                raise ValueError("Integer pair required")
            before = env.blocked_candidate_count
            feasible = env.feasible_actions()
            filtered = env.blocked_candidate_count - before
            matches = np.flatnonzero(np.all(feasible == np.asarray(pair), axis=1))
            if len(matches) != 1 or filtered < 0:
                raise ValueError("Recorded action differs from guarded support")
            total_filtered += int(filtered)
            states_with_filter += int(filtered > 0)
            _, reward, done, _ = env.step(int(matches[0]))
            total_reward += reward
            total_states += 1
        metrics = compute_metrics(env)
        if (not done or env.remaining_mask.any() or metrics.makespan > 720 + 1e-8
                or not math.isclose(metrics.total_tardiness, row["total_tardiness"], abs_tol=1e-7)
                or not math.isclose(-total_reward * REWARD_SCALE, metrics.total_tardiness, abs_tol=1e-7)):
            raise ValueError("Stored endpoint fails complete-day 720/reward replay")
    if not math.isclose(sum(row["total_tardiness"] for row in records),
                        endpoint["total_tardiness"], abs_tol=1e-7):
        raise ValueError("Endpoint sum differs")
    return {"days": len(days), "states": total_states,
            "filtered_candidates": total_filtered,
            "states_with_filter": states_with_filter}


def prepare(root: Path) -> dict:
    root = Path(root).resolve()
    d = root / "diagnostics" / anchor.RUN
    out = root / "results" / anchor.RUN
    if (d / "input_gate.json").exists() or (d / "source_gate.json").exists():
        raise FileExistsError("One prepared paired run only")
    summary = _read(out / "summary.json")
    report = _read(out / "drift_gate.json")
    if (summary.get("gate_sha256") != sha(out / "drift_gate.json")
            or summary.get("status") != "gate_passed"):
        raise ValueError("Original completed pretraining gate seal required")
    anchor.launch_allowed(report, now=time.time())
    if not torch.cuda.is_available():
        raise RuntimeError("Frozen CUDA paired comparison requires GPU")
    if lifecycle.hashes(map(Path, report["input_sha256"])) != report["input_sha256"]:
        raise ValueError("Original gate input identities changed")
    with anchor.borrowed_runtime():
        inputs = gain.freeze_inputs(root)
    if (len(inputs.get("training_ids", [])) != 12
            or len(inputs.get("validation_ids", [])) != 6
            or any("test-" in name for name in inputs["training_ids"] + inputs["validation_ids"])):
        raise ValueError("Frozen TRAIN12/VAL6, no TEST, required")
    protocol = {"run": anchor.RUN, "epoch": anchor.START, "deadline": anchor.DEADLINE,
                "no_new_compute_utc": anchor.NO_NEW_COMPUTE,
                "seed": anchor.SEED, "arms": {"control": {"beta": 0.},
                                               "anchored": {"beta": 1.}},
                "reference_kl_direction": "KL(BC4 || current)",
                "parent_sha256": anchor.PARENT_SHA,
                "drift_gate_sha256": sha(out / "drift_gate.json"),
                "train_days": 12, "validation_days": 6,
                "blocks": 6, "complete_days_per_block_per_arm": 16,
                "gamma": 1., "gae_lambda": 1., "reference_frozen": True,
                "same_episode_indices_and_per_day_rng_seed": True,
                "each_arm_on_policy_after_divergence": True,
                "legacy_actor_baseline_checkpoint_field_is_arm_name_only": True,
                "final_only": True, "test_evaluation": False,
                "guarded_ect_feasibility_support": True,
                "pure_model_gain_not_certified_by_this_stage": True}
    lifecycle.publish_json(d / "protocol_frozen.json", protocol)
    lifecycle.publish_json(d / "input_gate.json", inputs)
    source = lifecycle.hashes(_paths(root))
    lifecycle.publish_json(d / "source_gate.json", source)
    budget = {"epoch": anchor.START, "deadline": anchor.DEADLINE,
              "limit_seconds": 14400, "elapsed_seconds": 0.,
              "session_start_utc": None, "sessions": 0,
              "owner_pid": None, "reserve_seconds": 1200,
              "complete": False, "status": "prepared"}
    lifecycle.publish_json(d / "budget.json", budget)
    summary.update(status="prepared", source_gate_sha256=sha(d / "source_gate.json"),
                   input_gate_sha256=sha(d / "input_gate.json"))
    lifecycle.publish_json(out / "summary.json", summary)
    return {"prepared": True, "source_files": len(source),
            "training_days": 12, "validation_days": 6}


def worker(root: Path) -> int:
    root = Path(root).resolve()
    d = root / "diagnostics" / anchor.RUN
    out = root / "results" / anchor.RUN
    checkpoint_dir = root / "checkpoints" / anchor.RUN
    summary = _read(out / "summary.json")
    report = _read(out / "drift_gate.json")
    anchor.launch_allowed(report, now=time.time())
    if (summary.get("status") != "prepared" or summary.get("training_started") is not False
            or (out / "metrics.jsonl").exists() or checkpoint_dir.exists()):
        raise ValueError("Only original unlaunched paired run may start")
    source = _read(d / "source_gate.json")
    inputs = _read(d / "input_gate.json")
    if (lifecycle.hashes(_paths(root)) != source
            or lifecycle.hashes(map(Path, inputs["input_hashes"])) != inputs["input_hashes"]
            or lifecycle.hashes(map(Path, report["input_sha256"])) != report["input_sha256"]):
        raise ValueError("Frozen source/inputs changed before formal worker")
    budget = _read(d / "budget.json")
    if budget.get("sessions") != 0 or budget.get("epoch") != anchor.START:
        raise ValueError("Original one-shot continuous budget required")
    budget.update(session_start_utc=anchor.START, sessions=1,
                  owner_pid=os.getpid(), status="running")
    lifecycle.publish_json(d / "budget.json", budget)
    lifecycle.publish_json(d / "worker_identity.json",
                           {"actual_pid": os.getpid(), "started_utc": time.time()})
    summary.update(status="worker_running", training_started=True,
                   actual_pid=os.getpid(), complete=False)
    lifecycle.publish_json(out / "summary.json", summary)
    success = False
    try:
        with anchor.borrowed_runtime():
            result = gain.worker(root)
            if result != 0:
                raise RuntimeError("Original paired worker did not complete")
            verified = gain.verify_gain(root)
        cfg = ExperimentConfig.load(root / "configs/train_day_v2.yaml")
        train, valid = gain.p.select_pools(load_day_instances(cfg.processed_dir, "train"),
                                          load_day_instances(cfg.processed_dir, "validation"))
        audits = {}
        for name, endpoint in [("BC", verified["initial"]),
                               *[(arm, verified["arms"][arm]) for arm in anchor.NAMES]]:
            audits[name] = {"train": guard_filter_counts(endpoint["train"], train),
                            "validation": guard_filter_counts(endpoint["validation"], valid)}
        lifecycle.publish_json(out / "guard_audit.json", audits)
        if (lifecycle.hashes(_paths(root)) != source
                or lifecycle.hashes(map(Path, inputs["input_hashes"])) != inputs["input_hashes"]
                or lifecycle.hashes(map(Path, report["input_sha256"])) != report["input_sha256"]):
            raise ValueError("Frozen source/input changed during training")
        sealed = [out / "gain_report.json", out / "protocol.json", out / "metrics.jsonl",
                  out / "guard_audit.json", out / str(anchor.SEED) / "endpoint.json",
                  out / str(anchor.SEED) / "pair_commit.json",
                  *checkpoint_dir.rglob("*.pt")]
        receipt = {"owner_pid": os.getpid(), "seed": anchor.SEED,
                   "blocks_completed": 6, "source_hashes": source,
                   "input_hashes": inputs["input_hashes"],
                   "gate_input_hashes": report["input_sha256"],
                   "files": lifecycle.hashes(sealed),
                   "counts": {arm: verified["arms"][arm]["counts"] for arm in anchor.NAMES},
                   "parent_finite66": True, "final_finite66": True,
                   "guard_audit": audits, "test_days_read": False,
                   "training_complete": True, "safety_verified": True}
        lifecycle.publish_json(out / "verification_receipt.json", receipt)
        row = _read(out / "summary.json")
        row.update(status="verified_pending_exit", complete=False,
                   training_complete=True, safety_verified=True,
                   formal_data_modified=False, owner_pid=os.getpid(),
                   receipt_sha256=sha(out / "verification_receipt.json"),
                   gate_sha256=sha(out / "drift_gate.json"),
                   blocks_completed=6, test_evaluation=False,
                   stable_gain_claim=False, pure_model_gain_claim=False)
        lifecycle.publish_json(out / "summary.json", row)
        success = True
        return 0
    except BaseException as exc:
        row = _read(out / "summary.json") if (out / "summary.json").exists() else {}
        row.pop("aggregate", None)
        row.update(status="failed_no_comparison", complete=False,
                   training_complete=False, safety_verified=False,
                   error=f"{type(exc).__name__}: {exc}",
                   assessment="failed_no_comparison")
        lifecycle.publish_json(out / "summary.json", row)
        raise
    finally:
        budget = _read(d / "budget.json")
        budget.update(elapsed_seconds=max(float(budget["elapsed_seconds"]),
                                          time.time() - anchor.START) + 5,
                      session_start_utc=None, owner_pid=None,
                      status="pending_worker_exit" if success else "failed")
        lifecycle.publish_json(d / "budget.json", budget)


def finalize(root: Path, *, observed_session: int, observed_pid: int,
             observed_returncode: int) -> dict:
    root = Path(root).resolve()
    d = root / "diagnostics" / anchor.RUN
    out = root / "results" / anchor.RUN
    started = time.time()
    summary, budget = _read(out / "summary.json"), _read(d / "budget.json")
    receipt = _read(out / "verification_receipt.json")
    lock_clear = not any(p.exists() for p in (out / "run.lock", out / "run.lock.claim"))
    row = anchor.publication_gate(summary, budget, owner_pid=receipt["owner_pid"],
                                  observed_pid=observed_pid,
                                  observed_returncode=observed_returncode,
                                  locks_clear=lock_clear, now=time.time())
    if type(observed_session) is not int or observed_session <= 0:
        raise ValueError("Observed persistent worker session required")
    if (receipt["owner_pid"] != _read(d / "worker_identity.json")["actual_pid"]
            or receipt["seed"] != anchor.SEED or receipt["blocks_completed"] != 6
            or receipt["counts"] != {name: [8] * 12 for name in anchor.NAMES}
            or receipt["test_days_read"] is not False
            or receipt["parent_finite66"] is not True
            or receipt["final_finite66"] is not True
            or sha(out / "verification_receipt.json") != summary["receipt_sha256"]
            or receipt["source_hashes"] != _read(d / "source_gate.json")
            or receipt["input_hashes"] != _read(d / "input_gate.json")["input_hashes"]
            or receipt["gate_input_hashes"] != _read(out / "drift_gate.json")["input_sha256"]):
        raise ValueError("Sealed complete worker receipt/identity differs")
    if (lifecycle.hashes(_paths(root)) != receipt["source_hashes"]
            or lifecycle.hashes(map(Path, receipt["input_hashes"])) != receipt["input_hashes"]
            or lifecycle.hashes(map(Path, receipt["gate_input_hashes"])) != receipt["gate_input_hashes"]
            or lifecycle.hashes(map(Path, receipt["files"])) != receipt["files"]):
        raise ValueError("Source/input/endpoint/checkpoint seals changed")
    if time.time() + 120 >= anchor.DEADLINE:
        raise TimeoutError("Insufficient original publication tail")
    report = _read(out / "gain_report.json")
    aggregate = anchor.anchor_comparisons(report)
    filters = receipt["guard_audit"]
    total_filtered = sum(filters[name][split]["filtered_candidates"]
                         for name in ("BC", *anchor.NAMES)
                         for split in ("train", "validation"))
    elapsed = max(float(budget["elapsed_seconds"]), time.time() - anchor.START) + 120
    if elapsed >= 14400 or time.time() + 120 >= anchor.DEADLINE:
        raise TimeoutError("Original four-hour publication budget exhausted")
    try:
        budget.update(elapsed_seconds=elapsed, status="complete", complete=True,
                      observed_session=observed_session)
        lifecycle.publish_json(d / "budget.json", budget)
        row.update(status="complete", complete=True, aggregate=aggregate,
                   observed_session=observed_session,
                   elapsed_seconds=elapsed,
                   guard_filtered_candidates=total_filtered,
                   pure_model_gain_claim=False,
                   assessment="single_seed_short_anchor_screen_only")
        lifecycle.publish_json(out / "summary.json", row)
        if time.time() >= anchor.DEADLINE or time.time() - started >= 120:
            raise TimeoutError("Actual publication tail exceeded accounted allowance")
        return {"complete": True, "blocks": 6,
                "elapsed_seconds": elapsed, "guard_filtered_candidates": total_filtered}
    except BaseException as exc:
        row.pop("aggregate", None)
        row.update(status="failed_closure", complete=False,
                   assessment="failed_no_comparison", error=str(exc))
        lifecycle.publish_json(out / "summary.json", row)
        budget.update(elapsed_seconds=max(elapsed, time.time() - anchor.START) + 5,
                      status="failed", complete=False)
        lifecycle.publish_json(d / "budget.json", budget)
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("prepare", "worker", "finalize"), required=True)
    parser.add_argument("--observed-session", type=int)
    parser.add_argument("--observed-pid", type=int)
    parser.add_argument("--observed-returncode", type=int)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    if args.mode == "prepare":
        print(prepare(root), flush=True)
    elif args.mode == "worker":
        return worker(root)
    else:
        print(finalize(root, observed_session=args.observed_session,
                       observed_pid=args.observed_pid,
                       observed_returncode=args.observed_returncode), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
