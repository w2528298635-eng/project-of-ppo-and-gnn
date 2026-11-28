"""Bounded random-start PPO training for the sealed V3.2 synthetic benchmark."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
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

from vehicle_task_rl.graph.state_graph import FeatureSchema
from vehicle_task_rl.rebuild.legacy_audit import file_sha256
from vehicle_task_rl.rebuild.stage_a import compare_total_tardiness, evaluate_rule
from vehicle_task_rl.rebuild.v3_graph import V3GraphSchema, build_v3_state_graph
from vehicle_task_rl.rebuild.v3_micro_ppo import micro_ppo_update
from vehicle_task_rl.rebuild.v3_model import V3ActorCritic
from vehicle_task_rl.rebuild.v32_ppo import (
    collect_v32_rollout, greedy_v32_evaluate, summarize_v32_metrics,
)
from vehicle_task_rl.rebuild.v32_reader import load_v32_cohort


DATA_ROOT = ROOT / "data/synthetic/real_templates_day_v32_20261113"
DEFAULT_RUN = ROOT / "results/ppo_v32_20261113"
SEED = 20261113
CONFIG = {
    "algorithm": "PPO with Monte-Carlo return-to-go advantages",
    "initialization": "fresh random; no BC, heuristic demonstrations, or prior checkpoint",
    "reward": "negative step tardiness / 720; balance penalty disabled",
    "gamma": 1.0,
    "advantage": "episode Monte-Carlo return minus rollout critic value; standardized over update",
    "policy_clip": 0.2,
    "learning_rate": 3e-5,
    "epochs_per_update": 4,
    "episodes_per_update": 4,
    "effective_batch_transitions": 32,
    "microbatch_transitions": 2,
    "target_complete_categorical_kl": 0.02,
    "entropy_coefficient": 0.01,
    "value_coefficient": 0.5,
    "gradient_norm_clip": 0.5,
    "hidden_size": 128,
    "graph_layers": 2,
    "seed": SEED,
    "cohorts_read": ["train", "development"],
    "test_read": False,
    "confirmation_read": False,
    "selection_metric": "mean total tardiness on fixed 18-day stratified DEVELOPMENT subset",
    "full_evaluation": "all 150 DEVELOPMENT days by default; compare paired with ECT, EDD, min_slack",
}


def training_cutoff_seconds(max_wall_seconds: float,
                            evaluation_reserve_seconds: float = 1800.0) -> float:
    if (not math.isfinite(max_wall_seconds) or max_wall_seconds <= 0 or
            not math.isfinite(evaluation_reserve_seconds) or evaluation_reserve_seconds < 0):
        raise ValueError("invalid PPO wall-clock budget")
    reserve = min(evaluation_reserve_seconds, max_wall_seconds * 0.15)
    return max(0.0, max_wall_seconds - reserve)


def _atomic_json(path: Path, value: dict):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _atomic_torch_save(path: Path, value: dict):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _metric_rows(rows):
    return [{"instance_id": row["instance_id"],
             "total_tardiness_min": row["tardiness_min"],
             "within_720": row["within_720"],
             "completed": True} for row in rows]


def _stratified_dev_subset(days, count: int):
    if count <= 0:
        raise ValueError("development evaluation size must be positive")
    if count >= len(days):
        return list(days)
    groups = defaultdict(list)
    for day in sorted(days, key=lambda item: item.instance_id):
        parts = day.instance_id.split("-")
        if len(parts) < 5 or parts[2] not in {"60", "80", "100"}:
            raise ValueError("unexpected V3.2 development identity")
        groups[(parts[2], parts[3])].append(day)
    keys = sorted(groups)
    if count < len(keys):
        raise ValueError("development sample must cover every scale/scenario stratum")
    selected = []
    depth = 0
    while len(selected) < count:
        for key in keys:
            if depth < len(groups[key]):
                selected.append(groups[key][depth])
                if len(selected) == count:
                    break
        depth += 1
    return selected


def _build_model(train_days, normalization, device):
    base_schema = FeatureSchema(
        tuple(normalization["vehicle_categories"]),
        tuple(normalization["task_types"]),
        normalization["continuous_mean"],
        normalization["continuous_std"],
    )
    tonnage_levels = tuple(sorted({float(task.minimum_tonnage)
                                  for day in train_days for task in day.tasks}))
    schema = V3GraphSchema(base_schema, tonnage_levels)
    from vehicle_task_rl.env.scheduling import VehicleTaskEnv
    probe_day = train_days[0]
    graph = build_v3_state_graph(probe_day,
        VehicleTaskEnv(balance_lambda=0.0).reset(probe_day), schema)
    model = V3ActorCritic(graph.base.vehicle_x.shape[1], graph.base.task_x.shape[1],
                          graph.context.shape[1], hidden_size=128, layers=2).to(device)
    return model, schema


def _evaluate_rules(days):
    rules = {}
    for name in ("ect", "edd", "min_slack"):
        rows = [evaluate_rule(day, name) for day in days]
        rules[name] = {
            "days": len(rows),
            "mean_total_tardiness_min": float(np.mean(
                [row["total_tardiness_min"] for row in rows])),
            "median_total_tardiness_min": float(np.median(
                [row["total_tardiness_min"] for row in rows])),
            "within_720_rate": float(np.mean([row["within_720"] for row in rows])),
            "rows": rows,
        }
    return rules


def run(args):
    run_dir = (ROOT / args.run_dir).resolve() if not Path(args.run_dir).is_absolute() else Path(args.run_dir).resolve()
    if not run_dir.is_relative_to(ROOT) or run_dir == ROOT:
        raise ValueError("run directory must be a new child of the project root")
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing PPO run: {run_dir}")
    run_dir.mkdir(parents=True)
    lock_path = run_dir / "run.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, f"pid={os.getpid()}\n".encode("ascii"))
    os.close(descriptor)
    started = time.monotonic()
    max_seconds = args.wall_hours * 3600.0
    train_cutoff = training_cutoff_seconds(max_seconds)
    status = "running"
    update_log = run_dir / "updates.jsonl"
    manifest_path = DATA_ROOT / "manifest.json"
    manifest_sha = file_sha256(manifest_path)
    state = {"status": status, "started_utc": datetime.now(timezone.utc).isoformat(),
             "seed": SEED, "dataset_manifest_sha256": manifest_sha,
             "cohorts_read": ["train", "development"], "test_read": False,
             "confirmation_read": False, "config": CONFIG}
    _atomic_json(run_dir / "run_state.json", state)
    try:
        random.seed(SEED)
        np_rng = np.random.default_rng(SEED)
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
        torch.set_num_threads(1)
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        train_days = load_v32_cohort(DATA_ROOT, "train")
        dev_days = load_v32_cohort(DATA_ROOT, "development")
        if len(train_days) != 3000 or len(dev_days) != 150:
            raise ValueError("sealed V3.2 TRAIN/DEVELOPMENT counts differ from receipt")
        normalization = json.loads((DATA_ROOT / "normalization.json").read_text(encoding="utf-8"))
        if normalization.get("fit_split") != "train":
            raise ValueError("V3.2 normalization is not TRAIN-only")
        model, schema = _build_model(train_days, normalization, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
        eval_days = _stratified_dev_subset(dev_days, args.eval_days)
        data_info = {"dataset_root": str(DATA_ROOT.relative_to(ROOT)),
                     "manifest_sha256": manifest_sha,
                     "normalization_sha256": file_sha256(DATA_ROOT / "normalization.json"),
                     "train_days_loaded": len(train_days),
                     "development_days_loaded": len(dev_days),
                     "development_selection_days": len(eval_days),
                     "test_contents_loaded": False,
                     "confirmation_contents_loaded": False}
        _atomic_json(run_dir / "protocol.json", {"config": CONFIG, "data": data_info,
                       "device": device, "max_wall_hours": args.wall_hours,
                       "max_updates": args.max_updates, "evaluation_every": args.eval_every,
                       "final_evaluation_days": args.final_eval_days})

        def save_checkpoint(name, update, dev_metric):
            _atomic_torch_save(run_dir / name, {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "update": update, "seed": SEED,
                "dataset_manifest_sha256": manifest_sha,
                "development_metric": dev_metric,
                "elapsed_seconds": time.monotonic() - started,
            })

        initial_rows = greedy_v32_evaluate(model, eval_days, schema, device=device)
        best_metric = summarize_v32_metrics(initial_rows)["mean_total_tardiness_min"]
        best_update = 0
        save_checkpoint("best.pt", 0, best_metric)
        save_checkpoint("latest.pt", 0, best_metric)
        _atomic_json(run_dir / "initial_development.json", {
            "subset_days": len(eval_days), "metrics": summarize_v32_metrics(initial_rows),
            "rows": initial_rows})
        print(f"device={device} train={len(train_days)} dev={len(dev_days)} "
              f"initial_dev_tardiness={best_metric:.3f} seed={SEED}", flush=True)

        update = 0
        for update in range(1, args.max_updates + 1):
            if time.monotonic() - started >= train_cutoff:
                status = "training_stopped_for_evaluation_reserve"
                break
            indices = np_rng.integers(0, len(train_days), size=4)
            sampled_days = [train_days[int(index)] for index in indices]
            try:
                entries, rollout_rows = collect_v32_rollout(
                    model, sampled_days, schema, rng=np_rng, device=device,
                    should_stop=lambda: time.monotonic() - started >= train_cutoff)
            except TimeoutError:
                status = "training_stopped_for_evaluation_reserve"
                break
            ppo_stats = micro_ppo_update(
                model, optimizer, entries, epochs=4, microbatch=2,
                effective_batch=32, target_kl=0.02, rng=np_rng,
                should_stop=lambda: False)
            update_row = {
                "update": update,
                "rollout_days": [row["instance_id"] for row in rollout_rows],
                "mean_rollout_tardiness_min": float(np.mean(
                    [row["tardiness_min"] for row in rollout_rows])),
                "rollout_within_720_rate": float(np.mean(
                    [row["within_720"] for row in rollout_rows])),
                **ppo_stats,
                "elapsed_seconds": time.monotonic() - started,
            }
            save_checkpoint("latest.pt", update, best_metric)
            if update % args.eval_every == 0:
                eval_rows = greedy_v32_evaluate(model, eval_days, schema, device=device)
                eval_metric = summarize_v32_metrics(eval_rows)["mean_total_tardiness_min"]
                update_row["development_subset_tardiness_min"] = eval_metric
                if eval_metric < best_metric:
                    best_metric, best_update = eval_metric, update
                    save_checkpoint("best.pt", update, best_metric)
                _atomic_json(run_dir / "development_checkpoints.json", {
                    "evaluated_update": update, "best_update": best_update,
                    "best_subset_mean_tardiness_min": best_metric,
                    "latest_subset_mean_tardiness_min": eval_metric,
                    "selection_days": len(eval_days)})
            with update_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(update_row, ensure_ascii=False,
                                        allow_nan=False) + "\n")
            if update % 1 == 0:
                print(f"update={update} rollout_tardiness="
                      f"{update_row['mean_rollout_tardiness_min']:.2f} "
                      f"coverage={ppo_stats['optimization_coverage']:.3f} "
                      f"kl={ppo_stats['max_complete_categorical_kl']:.5f} "
                      f"elapsed={update_row['elapsed_seconds']:.1f}s", flush=True)
        else:
            status = "training_completed_update_limit"

        if "best.pt" not in {path.name for path in run_dir.glob("best.pt")}:
            raise FileNotFoundError("best checkpoint was not published")
        best_payload = torch.load(run_dir / "best.pt", map_location=device,
                                  weights_only=False)
        model.load_state_dict(best_payload["model_state_dict"])
        final_days = _stratified_dev_subset(dev_days, args.final_eval_days)
        final_rows = greedy_v32_evaluate(model, final_days, schema, device=device)
        dev_rules = _evaluate_rules(final_days)
        final_summary = summarize_v32_metrics(final_rows)
        final_comparisons = {}
        for rule, baseline in dev_rules.items():
            final_comparisons[rule] = compare_total_tardiness(
                _metric_rows(final_rows), baseline["rows"])
        _atomic_json(run_dir / "development_final.json", {
            "selected_update": int(best_payload["update"]),
            "selection_subset_mean_tardiness_min": best_metric,
            "all_development_metrics": final_summary,
            "paired_comparisons_to_reference_rules": final_comparisons,
            "policy_rows": final_rows,
            "reference_rules": dev_rules,
            "cohort": "development",
            "evaluated_days": len(final_days),
            "full_development_evaluation": len(final_days) == len(dev_days),
            "test_read": False,
            "confirmation_read": False,
        })
        status = "complete" if status == "running" else status
        elapsed = time.monotonic() - started
        state.update({"status": status, "completed_utc": datetime.now(timezone.utc).isoformat(),
                      "elapsed_seconds": elapsed, "updates_completed": update if status != "training_stopped_for_evaluation_reserve" else max(0, update - 1),
                      "selected_update": int(best_payload["update"]),
                      "final_development": final_summary,
                      "test_read": False, "confirmation_read": False})
        _atomic_json(run_dir / "run_state.json", state)
        _atomic_json(run_dir / "summary.json", state)
        print(f"finished status={status} updates={state['updates_completed']} "
              f"best_update={best_payload['update']} dev_mean_tardiness="
              f"{final_summary['mean_total_tardiness_min']:.3f} "
              f"within_720={final_summary['within_720_rate']:.3f}", flush=True)
        return state
    except Exception as exc:
        state.update({"status": "failed", "error": repr(exc),
                      "traceback": traceback.format_exc(),
                      "elapsed_seconds": time.monotonic() - started})
        _atomic_json(run_dir / "run_state.json", state)
        raise
    finally:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="results/ppo_v32_20261113")
    parser.add_argument("--wall-hours", type=float, default=4.0)
    parser.add_argument("--max-updates", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-days", type=int, default=18)
    parser.add_argument("--final-eval-days", type=int, default=150)
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    args = parser.parse_args()
    if (not math.isfinite(args.wall_hours) or args.wall_hours <= 0 or
            args.max_updates < 1 or args.eval_every < 1 or args.eval_days < 9 or
            args.final_eval_days < 9):
        parser.error("wall-hours/max-updates/eval cadence/sample size must be positive")
    run(args)


if __name__ == "__main__":
    main()
