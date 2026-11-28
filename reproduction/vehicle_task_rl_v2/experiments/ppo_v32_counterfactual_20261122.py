"""TRAIN-only screen and frozen four-arm V3.2 counterfactual-Critic campaign.

All run products are written to a caller-supplied D: drive directory. TEST and
confirmation cohorts are never loaded by this entry point.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA_ROOT = ROOT / "data/synthetic/real_templates_day_v32_20261113"
EXPECTED_MANIFEST_SHA256 = "2ade5980527aa068f0d8ff437dbe26ee6666939c8dcc3f612539ca0a32316e0d"
SOURCE_FILES = (
    "src/vehicle_task_rl/rebuild/v3_model.py",
    "src/vehicle_task_rl/rebuild/v3_graph.py",
    "src/vehicle_task_rl/rebuild/v32_reader.py",
    "src/vehicle_task_rl/rebuild/v32_action_critic.py",
    "src/vehicle_task_rl/rebuild/v32_counterfactual_branch.py",
    "src/vehicle_task_rl/rebuild/v32_counterfactual_ppo.py",
    "src/vehicle_task_rl/rebuild/v32_counterfactual_run.py",
    "experiments/ppo_v32_train_20261113.py",
    "experiments/ppo_v32_counterfactual_20261122.py",
)

from vehicle_task_rl.graph.state_graph import FeatureSchema
from vehicle_task_rl.rebuild.v3_graph import V3GraphSchema, build_v3_state_graph
from vehicle_task_rl.rebuild.v32_counterfactual_branch import PairReceipt
from vehicle_task_rl.rebuild.v32_counterfactual_ppo import (
    collect_counterfactual_rollout, counterfactual_ppo_update,
    vcritic_ppo_update,
)
from vehicle_task_rl.rebuild.v32_counterfactual_run import (
    build_arm_models, evaluate_actor_only, screen_gate,
)
from vehicle_task_rl.rebuild.v32_reader import load_v32_cohort
from vehicle_task_rl.env.scheduling import VehicleTaskEnv


CONFIG = {
    "method": "scarcity-gated paired continuation supervision for detached action-Q critic",
    "arms": {"A": "original V-Critic PPO", "B": "Q-Critic with factual MC labels",
             "C": "B plus scarcity-gated paired continuation labels",
             "D": "B plus matched-count random flexible-state continuations"},
    "initialization": "fresh random; same Actor/V-Critic per seed; B/C/D same Q head",
    "reward": "negative step tardiness / 720; full days, no horizon truncation",
    "gamma": 1.0, "policy_clip": 0.2, "learning_rate": 3e-5,
    "epochs_per_update": 4, "episodes_per_update": 4,
    "effective_batch_transitions": 32, "microbatch_transitions": 2,
    "target_complete_categorical_kl": 0.02, "entropy_coefficient": 0.01,
    "value_coefficient": 0.5, "q_coefficient": 1.0,
    "gradient_norm_clip": 0.5, "q_advantage_warmup_updates": 10,
    "q_advantage_activation_update": 11, "branch_repeats": 2,
    "screen_updates": 20, "formal_updates_per_seed_arm": 190,
    "formal_seeds": [20261122, 20261123, 20261124],
    "screen_diagnostic_train_days": 60,
    "screen_min_gate_coverage": 0.05,
    "screen_min_diagnostic_pairs": 30,
    "screen_min_pairwise_accuracy": 0.50,
    "test_read": False, "confirmation_read": False,
    "development_read_until_all_formal_updates_complete": True,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, sort_keys=True, indent=2,
                                ensure_ascii=False, allow_nan=False) + "\n",
                     encoding="utf-8")
    os.replace(temp, path)


def _atomic_torch(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def _schema_and_probe(train_days, normalization):
    base_schema = FeatureSchema(
        tuple(normalization["vehicle_categories"]),
        tuple(normalization["task_types"]),
        normalization["continuous_mean"], normalization["continuous_std"])
    levels = tuple(sorted({float(task.minimum_tonnage)
                           for day in train_days for task in day.tasks}))
    schema = V3GraphSchema(base_schema, levels)
    day = train_days[0]
    observation = VehicleTaskEnv(balance_lambda=0.0, reward_scale_min=720.0,
                                 day_horizon_min=None).reset(day)
    return schema, build_v3_state_graph(day, observation, schema)


def _pairwise_accuracy(rows: list[dict]) -> tuple[int, float | None]:
    comparisons = []
    for row in rows:
        receipt = row.get("branch_receipt")
        prediction = row.get("q_pair_predictions")
        if not isinstance(receipt, PairReceipt) or prediction is None:
            continue
        high = float(np.mean([item.suffix_reward_sum
                              for item in receipt.high_continuations]))
        low = float(np.mean([item.suffix_reward_sum
                             for item in receipt.low_continuations]))
        q_gap, target_gap = float(prediction[0] - prediction[1]), high - low
        if not (math.isfinite(q_gap) and math.isfinite(target_gap)):
            raise FloatingPointError("nonfinite held-out Q-order diagnostic")
        if target_gap == 0.0:
            comparisons.append(0.5)
        elif q_gap == 0.0:
            comparisons.append(0.5)
        else:
            comparisons.append(float((q_gap > 0) == (target_gap > 0)))
    return len(comparisons), (float(np.mean(comparisons)) if comparisons else None)


def _save_update(run_root, stage, seed, arm, update, model, optimizer,
                 manifest_sha, elapsed, extra):
    directory = run_root / stage / f"seed-{seed}" / f"arm-{arm}"
    directory.mkdir(parents=True, exist_ok=True)
    _atomic_torch(directory / "latest.pt", {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "seed": seed, "arm": arm, "update": update,
        "dataset_manifest_sha256": manifest_sha,
        "elapsed_seconds": elapsed,
        "extra": extra,
    })


def _append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def run_campaign(run_root: Path, *, wall_hours: float = 12.0,
                 device_name: str = "cuda") -> dict:
    run_root = Path(run_root).resolve()
    if run_root.drive.upper() != "D:" or run_root.exists():
        raise ValueError("run root must be a new, non-existing directory on D:")
    if not math.isfinite(wall_hours) or wall_hours <= 0:
        raise ValueError("wall-hours must be positive and finite")
    manifest_path = DATA_ROOT / "manifest.json"
    manifest_sha = _sha256(manifest_path)
    if manifest_sha.lower() != EXPECTED_MANIFEST_SHA256:
        raise ValueError("sealed V3.2 manifest SHA-256 differs from pre-registration")
    sources = {name: _sha256(ROOT / name) for name in SOURCE_FILES}
    run_root.mkdir(parents=True, exist_ok=False)
    claim = run_root / "campaign.lock"
    fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, f"pid={os.getpid()}\n".encode("ascii"))
    os.close(fd)
    started = time.monotonic()
    budget = wall_hours * 3600.0
    # Keep the last quarter of the bounded window for checkpoints and safety closure.
    train_deadline = started + budget * 0.75
    status = "running"
    state_path = run_root / "campaign_state.json"
    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": CONFIG,
        "dataset_root": str(DATA_ROOT),
        "dataset_manifest_sha256": manifest_sha,
        "normalization_sha256": _sha256(DATA_ROOT / "normalization.json"),
        "source_sha256": sources,
        "device": device_name,
        "wall_hours": wall_hours,
        "train_deadline_elapsed_seconds": budget * 0.75,
        "test_read": False, "confirmation_read": False,
        "screen_diagnostic_selection": "last 60 TRAIN instance IDs sorted lexically; excluded from screen fitting",
        "formal_checkpoint_rule": "fixed 190 updates; no best-checkpoint selection",
        "interpretation": "method candidate; not a novelty or superiority claim",
    }
    _atomic_json(run_root / "protocol.json", protocol)
    state = {"status": status, "started_utc": protocol["created_utc"],
             "dataset_manifest_sha256": manifest_sha,
             "test_read": False, "confirmation_read": False,
             "elapsed_seconds": 0.0}
    _atomic_json(state_path, state)

    try:
        random.seed(20261122)
        np.random.seed(20261122)
        torch.manual_seed(20261122)
        if device_name == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable")
            torch.cuda.manual_seed_all(20261122)
            torch.set_num_threads(1)
        train_days = load_v32_cohort(DATA_ROOT, "train")
        if len(train_days) != 3000 or any(day.split.value != "train" for day in train_days):
            raise ValueError("TRAIN cohort identity/count mismatch")
        norm = json.loads((DATA_ROOT / "normalization.json").read_text(encoding="utf-8"))
        if norm.get("fit_split") != "train":
            raise ValueError("normalization is not TRAIN-only")
        train_days = sorted(train_days, key=lambda day: day.instance_id)
        diagnostic_days = train_days[-CONFIG["screen_diagnostic_train_days"]:]
        fitting_days = train_days[:-CONFIG["screen_diagnostic_train_days"]]
        if set(day.instance_id for day in diagnostic_days) & set(
                day.instance_id for day in fitting_days):
            raise ValueError("screen diagnostic days overlap fitting cohort")
        schema, graph = _schema_and_probe(train_days, norm)
        run_device = torch.device(device_name)
        _atomic_json(run_root / "data_gate.json", {
            "train_days": len(train_days),
            "screen_fit_days": len(fitting_days),
            "screen_diagnostic_days": [day.instance_id for day in diagnostic_days],
            "manifest_sha256": manifest_sha,
            "normalization_sha256": _sha256(DATA_ROOT / "normalization.json"),
            "confirmation_read": False, "test_read": False,
        })

        # TRAIN-only 20-update C-arm screen. Diagnostic IDs are held out from updates.
        screen_seed = 20261122
        screen_models = build_arm_models(graph, seed=screen_seed, device=run_device)
        screen_model = screen_models["C"]
        screen_optimizer = torch.optim.Adam(screen_model.parameters(), lr=3e-5)
        fit_rng = np.random.default_rng(screen_seed)
        actor_rng = torch.Generator(device=run_device).manual_seed(screen_seed + 7)
        optim_rng = np.random.default_rng(screen_seed + 11)
        covered_train_ids: set[str] = set()
        sampled_train_ids: set[str] = set()
        screen_updates = []
        for update in range(1, CONFIG["screen_updates"] + 1):
            if time.monotonic() >= train_deadline:
                status = "stopped_before_screen_complete"
                raise TimeoutError("wall-clock safety reserve reached during screen")
            sampled = [fitting_days[int(index)] for index in
                       fit_rng.integers(0, len(fitting_days), size=4)]
            sampled_train_ids.update(day.instance_id for day in sampled)
            entries, rows = collect_counterfactual_rollout(
                screen_model, sampled, schema, arm="C",
                day_rng=np.random.default_rng(screen_seed + update),
                actor_rng=actor_rng, branch_seed=screen_seed * 1000 + update,
                branch_repeats=2, device=run_device,
                should_stop=lambda: time.monotonic() >= train_deadline)
            covered_train_ids.update(row["instance_id"] for row in rows
                                     if row["gate_found"])
            stats = counterfactual_ppo_update(
                screen_model, screen_optimizer, entries, arm="C",
                update_index=update, epochs=4, effective_batch=32,
                microbatch=2, target_kl=0.02, entropy_coefficient=0.01,
                value_coefficient=0.5, q_coefficient=1.0,
                gradient_norm_clip=0.5, rng=optim_rng,
                should_stop=lambda: time.monotonic() >= train_deadline)
            elapsed = time.monotonic() - started
            row = {"update": update, "sampled_ids": [d.instance_id for d in sampled],
                   "gate_days": sum(bool(x["gate_found"]) for x in rows),
                   "branch_days": sum(x["branch_receipt"] is not None for x in rows),
                   "mean_tardiness_min": float(np.mean(
                       [x["total_tardiness_min"] for x in rows])),
                   **stats, "elapsed_seconds": elapsed}
            _append_jsonl(run_root / "screen_updates.jsonl", row)
            _save_update(run_root, "screen", screen_seed, "C", update,
                         screen_model, screen_optimizer, manifest_sha, elapsed,
                         {"status": "screen_in_progress"})
            screen_updates.append(row)
            print(f"screen update={update}/{CONFIG['screen_updates']} "
                  f"gate_days={row['gate_days']}/4 branch_days={row['branch_days']}/4 "
                  f"elapsed={elapsed:.1f}s", flush=True)

        # Held-out TRAIN diagnostics: collect branches but do not update on them.
        diagnostic_actor_rng = torch.Generator(device=run_device).manual_seed(
            screen_seed + 900_001)
        _, diagnostic_rows = collect_counterfactual_rollout(
            screen_model, diagnostic_days, schema, arm="C",
            day_rng=np.random.default_rng(screen_seed + 900_002),
            actor_rng=diagnostic_actor_rng, branch_seed=screen_seed + 900_003,
            branch_repeats=2, device=run_device,
            should_stop=lambda: time.monotonic() >= train_deadline)
        diagnostic_pairs, ordering = _pairwise_accuracy(diagnostic_rows)
        screen_result = screen_gate(
            sampled_days=len(sampled_train_ids),
            gate_days=len(covered_train_ids), diagnostic_pairs=diagnostic_pairs,
            pairwise_accuracy=ordering, complete_paths=True, finite=True)
        screen_result.update({
            "screen_updates": len(screen_updates),
            "sampled_unique_train_days": len(sampled_train_ids),
            "covered_unique_train_days": len(covered_train_ids),
            "diagnostic_train_days": len(diagnostic_days),
            "diagnostic_gate_days": sum(bool(row["gate_found"])
                                         for row in diagnostic_rows),
            "diagnostic_branch_pairs": diagnostic_pairs,
            "pairwise_accuracy": ordering,
            "diagnostic_instance_ids": [row["instance_id"]
                                         for row in diagnostic_rows],
            "test_read": False, "confirmation_read": False,
        })
        _atomic_json(run_root / "screen_result.json", screen_result)
        print(f"screen status={screen_result['status']} "
              f"coverage={screen_result.get('gate_coverage')} "
              f"q_order={ordering} pairs={diagnostic_pairs}", flush=True)
        if screen_result["status"] != "pass":
            status = "screen_failed_no_formal_training"
            return screen_result

        # Frozen formal: same four sampled TRAIN IDs, independent random streams per arm.
        formal_seeds = tuple(CONFIG["formal_seeds"])
        all_formal_done = True
        for seed in formal_seeds:
            models = build_arm_models(graph, seed=seed, device=run_device)
            optimizers = {arm: torch.optim.Adam(model.parameters(), lr=3e-5)
                          for arm, model in models.items()}
            sampling_rng = np.random.default_rng(seed + 101)
            arm_day_rng = {arm: np.random.default_rng(seed + 1001)
                           for arm in "ABCD"}
            arm_actor_rng = {arm: torch.Generator(device=run_device).manual_seed(seed + 2001)
                             for arm in "ABCD"}
            arm_optim_rng = {arm: np.random.default_rng(seed + 3001)
                             for arm in "ABCD"}
            for update in range(1, CONFIG["formal_updates_per_seed_arm"] + 1):
                if time.monotonic() >= train_deadline:
                    all_formal_done = False
                    status = "stopped_at_wall_clock_safety_boundary"
                    break
                sampled = [train_days[int(index)] for index in
                           sampling_rng.integers(0, len(train_days), size=4)]
                day_ids = [day.instance_id for day in sampled]
                collected = {}
                for arm in "ABC":
                    entries, rows = collect_counterfactual_rollout(
                        models[arm], sampled, schema, arm=arm,
                        day_rng=np.random.default_rng(seed * 10_000 + update),
                        actor_rng=arm_actor_rng[arm],
                        branch_seed=seed * 1_000_000 + update,
                        branch_repeats=2, device=run_device,
                        should_stop=lambda: time.monotonic() >= train_deadline)
                    collected[arm] = (entries, rows)
                c_gate_ids = {row["instance_id"] for row in collected["C"][1]
                              if row["gate_found"]}
                entries_d, rows_d = collect_counterfactual_rollout(
                    models["D"], sampled, schema, arm="D",
                    day_rng=np.random.default_rng(seed * 10_000 + update),
                    actor_rng=arm_actor_rng["D"],
                    branch_seed=seed * 1_000_000 + update,
                    branch_repeats=2, matched_gate_ids=c_gate_ids,
                    device=run_device,
                    should_stop=lambda: time.monotonic() >= train_deadline)
                collected["D"] = (entries_d, rows_d)
                update_rows = []
                for arm in "ABCD":
                    entries, day_rows = collected[arm]
                    if arm == "A":
                        stats = vcritic_ppo_update(
                            models[arm], optimizers[arm], entries,
                            epochs=4, effective_batch=32, microbatch=2,
                            target_kl=0.02, rng=arm_optim_rng[arm],
                            should_stop=lambda: time.monotonic() >= train_deadline)
                    else:
                        stats = counterfactual_ppo_update(
                            models[arm], optimizers[arm], entries, arm=arm,
                            update_index=update, epochs=4, effective_batch=32,
                            microbatch=2, target_kl=0.02,
                            entropy_coefficient=0.01, value_coefficient=0.5,
                            q_coefficient=1.0, gradient_norm_clip=0.5,
                            rng=arm_optim_rng[arm],
                            should_stop=lambda: time.monotonic() >= train_deadline)
                    elapsed = time.monotonic() - started
                    rec = {"seed": seed, "arm": arm, "update": update,
                           "sampled_ids": day_ids,
                           "gate_days": sum(bool(x["gate_found"]) for x in day_rows),
                           "branch_days": sum(x["branch_receipt"] is not None
                                              for x in day_rows),
                           "mean_tardiness_min": float(np.mean(
                               [x["total_tardiness_min"] for x in day_rows])),
                           **stats, "elapsed_seconds": elapsed}
                    _append_jsonl(run_root / "formal_updates.jsonl", rec)
                    _save_update(run_root, "formal", seed, arm, update,
                                 models[arm], optimizers[arm], manifest_sha,
                                 elapsed, {"sampled_ids": day_ids,
                                          "test_read": False})
                    update_rows.append(rec)
                    print(f"formal seed={seed} arm={arm} update={update}/190 "
                          f"branches={rec['branch_days']} "
                          f"elapsed={elapsed:.1f}s", flush=True)
                _atomic_json(run_root / "progress.json", {
                    "seed": seed, "update": update,
                    "completed_updates_per_arm": update,
                    "status": "running", "test_read": False,
                    "confirmation_read": False,
                    "elapsed_seconds": time.monotonic() - started,
                })
            if not all_formal_done:
                break

        if not all_formal_done:
            status = "formal_incomplete_wall_budget"
            result = {"status": status, "screen": screen_result,
                      "test_read": False, "confirmation_read": False}
            _atomic_json(run_root / "summary.json", result)
            return result

        # Only after all fixed updates: one pure-Actor pass over DEVELOPMENT.
        dev_days = load_v32_cohort(DATA_ROOT, "development")
        if len(dev_days) != 150:
            raise ValueError("DEVELOPMENT count differs from sealed benchmark")
        final_rows = {}
        for seed in formal_seeds:
            for arm in "ABCD":
                cp = torch.load(run_root / "formal" / f"seed-{seed}" /
                                f"arm-{arm}" / "latest.pt",
                                map_location=run_device, weights_only=False)
                model = build_arm_models(graph, seed=seed, device=run_device)[arm]
                model.load_state_dict(cp["model_state_dict"], strict=True)
                final_rows[f"{seed}-{arm}"] = evaluate_actor_only(
                    model, dev_days, schema, device=run_device,
                    should_stop=lambda: time.monotonic() >= started + budget - 600.0)
        _atomic_json(run_root / "development_final.json", {
            "cohort": "development", "days": len(dev_days),
            "results": final_rows, "test_read": False,
            "confirmation_read": False,
        })
        status = "fixed_updates_complete_development_evaluated"
        result = {"status": status, "screen": screen_result,
                  "elapsed_seconds": time.monotonic() - started,
                  "test_read": False, "confirmation_read": False}
        _atomic_json(run_root / "summary.json", result)
        return result
    except TimeoutError as exc:
        status = "stopped_at_wall_budget_incomplete"
        result = {"status": status, "error": str(exc),
                  "elapsed_seconds": time.monotonic() - started,
                  "test_read": False, "confirmation_read": False}
        _atomic_json(run_root / "summary.json", result)
        return result
    except Exception as exc:
        status = "failed"
        state.update({"status": status, "error": repr(exc),
                      "traceback": traceback.format_exc(),
                      "elapsed_seconds": time.monotonic() - started})
        _atomic_json(state_path, state)
        raise
    finally:
        state.update({"status": status,
                      "elapsed_seconds": time.monotonic() - started,
                      "test_read": False, "confirmation_read": False})
        _atomic_json(state_path, state)
        claim.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True,
                        help="new D: drive directory for all run data/checkpoints")
    parser.add_argument("--wall-hours", type=float, default=12.0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    try:
        result = run_campaign(Path(args.run_root), wall_hours=args.wall_hours,
                              device_name=args.device)
    except Exception as error:
        print(f"campaign failed: {error!r}", flush=True)
        raise
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
