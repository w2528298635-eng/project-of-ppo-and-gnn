"""One frozen TRAIN-only same-state paired-return advantage stage.

No old experiment is resumed or edited. Sampling uses private generators and
compatibility-only action support; this module never evaluates TEST.
"""

from __future__ import annotations

from dataclasses import asdict
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from experiments.critic_probe.trajectory import REWARD_SCALE
from vehicle_task_rl.algorithms.ppo import RolloutBuffer
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template


RUN = "ppo_paired_advantage_20261013"
EPOCH = 1791869817
DEADLINE = EPOCH + 21600
NO_NEW_COMPUTE = DEADLINE - 1200
PARENT_SHA = "4f97e83239c3b13a4075bfa3c6c9b6e92fff3e97029ada83d998ad27757efeb3"
SEED = 13101342


def select_train_panel(bank) -> tuple:
    selected = []
    for scale in (60, 80, 100):
        group = sorted((day for day in bank if day.n_tasks == scale
                        and day.split == DatasetSplit.TRAIN),
                       key=lambda day: day.instance_id)
        if len(group) < 4 or any(not day.instance_id.startswith(f"train-{scale}-")
                                 for day in group):
            raise ValueError("Frozen TRAIN scale panel incomplete")
        selected.extend(group[:4])
    if len({day.instance_id for day in selected}) != 12:
        raise ValueError("Duplicate TRAIN panel day")
    return tuple(selected)


def gate_launch_allowed(report: dict, *, now: float) -> bool:
    if not math.isfinite(now) or now < EPOCH or now >= NO_NEW_COMPUTE:
        raise TimeoutError("Continuous six-hour computation window exhausted")
    if report.get("passed") is not True or report.get("test_days_read") is not False:
        raise ValueError("Complete TRAIN-only paired gate did not pass")
    return True


def paired_advantage(original_tardiness: float, alternative_tardiness: float) -> float:
    values = (original_tardiness, alternative_tardiness)
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("Finite nonnegative paired tardiness required")
    return (alternative_tardiness - original_tardiness) / REWARD_SCALE


def _generator(device: torch.device, seed: int) -> torch.Generator:
    if type(seed) is not int or seed < 0:
        raise ValueError("Nonnegative integer private seed required")
    return torch.Generator(device=device).manual_seed(seed)


def draw_first_pair(logits: torch.Tensor, seed: int) -> tuple[int, int]:
    if logits.ndim != 1 or not logits.numel() or not torch.isfinite(logits).all():
        raise ValueError("Finite nonempty first-action logits required")
    probabilities = torch.softmax(logits.detach(), 0)
    indices = torch.multinomial(probabilities, 2, replacement=True,
                                generator=_generator(logits.device, seed))
    return int(indices[0].item()), int(indices[1].item())


def _env() -> VehicleTaskEnv:
    return VehicleTaskEnv(balance_lambda=0, reward_scale_min=REWARD_SCALE,
                          day_horizon_min=None)


def _branch(model, day, schema, template, first_index: int, seed: int,
            buffer: RolloutBuffer | None, should_stop):
    env = _env()
    observation = env.reset(day)
    device = next(model.parameters()).device
    continuation = _generator(device, seed)
    actions, total = [], 0.
    for step in range(day.n_tasks):
        if should_stop():
            raise TimeoutError("Incomplete branch discarded")
        graph = build_state_graph(day, observation, schema, 5, template=template,
                                  action_time_features=True)
        if not np.array_equal(graph.action_pairs, env.feasible_actions()):
            raise ValueError("Unguarded compatible action support/order changed")
        with torch.no_grad():
            logits, value = model(graph.to(device))
            if not torch.isfinite(logits).all() or not torch.isfinite(value).all():
                raise FloatingPointError("Nonfinite policy or value")
            probs = torch.softmax(logits.reshape(-1), 0)
            index = (first_index if step == 0 else int(torch.multinomial(
                probs, 1, generator=continuation).item()))
            if not 0 <= index < len(graph.action_pairs):
                raise ValueError("First action outside identical legal support")
            log_prob = torch.log_softmax(logits.reshape(-1), 0)[index]
        pair = tuple(int(x) for x in graph.action_pairs[index])
        next_observation, reward, done, _ = env.step(index)
        if buffer is not None:
            buffer.add(day, observation, pair, float(log_prob), float(value),
                       reward, done, graph=graph)
        actions.append(list(pair))
        total += reward
        observation = next_observation
    metrics = asdict(compute_metrics(env))
    if (not done or env.remaining_mask.any() or len(actions) != day.n_tasks
            or sorted(pair[1] for pair in actions) != list(range(day.n_tasks))
            or metrics["makespan"] > 720 + 1e-8
            or not math.isfinite(total)
            or not math.isclose(-total * REWARD_SCALE,
                                metrics["total_tardiness"], abs_tol=1e-7)):
        raise ValueError("Incomplete, >720, or reward-inconsistent branch")
    return {"actions": actions, "total_tardiness": metrics["total_tardiness"],
            "makespan": metrics["makespan"], "reward": total,
            "complete": True, "filtered_candidates": env.blocked_candidate_count}


def paired_rollout(model, day, schema, *, seed: int,
                   buffer: RolloutBuffer | None = None, should_stop=lambda: False) -> dict:
    if day.split != DatasetSplit.TRAIN or not day.instance_id.startswith("train-"):
        raise ValueError("Paired advantage is TRAIN only")
    model.eval()
    env = _env()
    observation = env.reset(day)
    template = build_state_graph_template(day, schema)
    graph = build_state_graph(day, observation, schema, 5, template=template,
                              action_time_features=True)
    if not np.array_equal(graph.action_pairs, env.feasible_actions()):
        raise ValueError("Initial unguarded support differs")
    with torch.no_grad():
        logits, value = model(graph.to(next(model.parameters()).device))
    if not torch.isfinite(value).all():
        raise FloatingPointError("Nonfinite initial value")
    first, alternative = draw_first_pair(logits.reshape(-1), seed)
    original_row = _branch(model, day, schema, template, first, seed + 1,
                           buffer, should_stop)
    alternative_row = _branch(model, day, schema, template, alternative,
                              seed + 1, None, should_stop)
    signal = paired_advantage(original_row["total_tardiness"],
                              alternative_row["total_tardiness"])
    return {"instance_id": day.instance_id, "scale": day.n_tasks,
            "complete": True, "original_complete": original_row["complete"],
            "alternative_complete": alternative_row["complete"],
            "original_action": original_row["actions"][0],
            "alternative_action": alternative_row["actions"][0],
            "original_tardiness": original_row["total_tardiness"],
            "alternative_tardiness": alternative_row["total_tardiness"],
            "original_makespan": original_row["makespan"],
            "alternative_makespan": alternative_row["makespan"],
            "original_actions": original_row["actions"],
            "alternative_actions": alternative_row["actions"],
            "filtered_candidates": original_row["filtered_candidates"]
                                   + alternative_row["filtered_candidates"],
            "raw_advantage": signal}


def screen_gate(rows: list[dict]) -> dict:
    if type(rows) is not list or len(rows) != 48:
        raise ValueError("Exactly 48 predeclared TRAIN first-state pairs required")
    expected = {(f"train-{scale}-{day:03d}", scale, replicate)
                for scale in (60, 80, 100) for day in range(4)
                for replicate in range(4)}
    seen, informative = set(), []
    for row in rows:
        key = (row.get("instance_id"), row.get("scale"), row.get("replicate"))
        if key not in expected or key in seen:
            raise ValueError("Foreign or duplicate TRAIN gate identity")
        seen.add(key)
        if any(row.get(k) is not True for k in
               ("complete", "original_complete", "alternative_complete")):
            raise ValueError("Incomplete paired branch")
        if row.get("filtered_candidates") not in (None, 0):
            raise ValueError("ECT-filtered candidate in unguarded gate")
        for key_name in ("original_tardiness", "alternative_tardiness",
                         "original_makespan", "alternative_makespan"):
            value = row.get(key_name)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError("Finite nonnegative gate metrics required")
        if max(row["original_makespan"], row["alternative_makespan"]) > 720 + 1e-8:
            raise ValueError(">720 paired branch")
        if abs(row["alternative_tardiness"] - row["original_tardiness"]) > 1e-8:
            informative.append(row)
    if seen != expected:
        raise ValueError("Incomplete frozen TRAIN panel")
    days = {row["instance_id"] for row in informative}
    scales = {row["scale"] for row in informative}
    return {"passed": len(informative) >= 4 and len(days) >= 3 and len(scales) >= 2,
            "pairs": 48, "non_tie_pairs": len(informative),
            "informative_days": len(days), "informative_scales": len(scales),
            "test_days_read": False, "ect_filter_disabled": True}


def run_gate(root: Path) -> dict:
    """Single-use sealed BC4 TRAIN screen; never optimizes or reads VAL/TEST."""
    from experiments.critic_probe.runner import atomic_json
    from experiments.critic_probe.trajectory import load_frozen_parent, sha
    from vehicle_task_rl.config import ExperimentConfig
    from vehicle_task_rl.synthetic.day_audit import load_day_instances

    root = Path(root).resolve()
    output = root / "results" / RUN
    if output.exists():
        raise FileExistsError("Original TRAIN gate already attempted")
    output.mkdir(parents=True)
    stage = root / "diagnostics" / RUN
    stage.mkdir(parents=True, exist_ok=True)
    started = time.time()
    summary = {"run": RUN, "status": "gate_running", "complete": False,
               "pairs_completed": 0, "training_started": False,
               "validation_days_read": False, "test_days_read": False,
               "epoch": EPOCH, "deadline": DEADLINE}
    atomic_json(output / "summary.json", summary)
    try:
        if started < EPOCH or started >= NO_NEW_COMPUTE:
            raise TimeoutError("Original continuous gate window exhausted")
        torch.set_num_threads(2)
        cfg = ExperimentConfig.load(root / "configs/train_day_v2.yaml")
        parent_path = cfg.checkpoints_dir / "best_validation.pt"
        if sha(parent_path) != PARENT_SHA:
            raise ValueError("Frozen BC4 pointer changed")
        bank = select_train_panel(load_day_instances(cfg.processed_dir, "train"))
        manifest = json.loads((cfg.processed_dir / "manifest.json").read_text(encoding="utf-8"))
        records = {row["instance_id"]: row for row in manifest["records"]
                   if row["split"] == "train"}
        inputs = [root / "configs/train_day_v2.yaml", parent_path,
                  cfg.processed_dir / "manifest.json", cfg.processed_dir / "normalization.json",
                  *[cfg.processed_dir / records[day.instance_id]["instance_path"]
                    for day in bank]]
        sources = [root / "experiments/ppo_paired_advantage_20261013.py",
                   root / "tests/day/test_ppo_paired_advantage_20261013.py",
                   root / "diagnostics/ppo_paired_advantage_20261013/设计冻结.md",
                   root / "docs/superpowers/plans/2026-10-13-ppo-paired-advantage.md",
                   root / "src/vehicle_task_rl/env/scheduling.py",
                   root / "src/vehicle_task_rl/graph/state_graph.py",
                   root / "src/vehicle_task_rl/algorithms/ppo.py"]
        input_sha = {str(p): sha(p) for p in inputs}
        source_sha = {str(p): sha(p) for p in sources}
        atomic_json(stage / "input_gate.json", {"hashes": input_sha,
                    "training_ids": [day.instance_id for day in bank],
                    "validation_days_read": False, "test_days_read": False})
        atomic_json(stage / "source_gate.json", source_sha)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, schema, _ = load_frozen_parent(cfg, parent_path, PARENT_SHA, device)
        rows = []
        for day in bank:
            for replicate in range(4):
                if time.time() >= NO_NEW_COMPUTE:
                    raise TimeoutError("No new compute within final 20-minute reserve")
                day_index = next(i for i, x in enumerate(bank) if x.instance_id == day.instance_id)
                seed = 1310134200 + 4 * day_index + replicate
                row = paired_rollout(model, day, schema, seed=seed,
                                     should_stop=lambda: time.time() >= NO_NEW_COMPUTE)
                row.update(replicate=replicate, seed=seed)
                atomic_json(output / f"gate-{len(rows):03d}.json", row)
                rows.append(row)
                summary["pairs_completed"] = len(rows)
                atomic_json(output / "summary.json", summary)
                print(f"gate_pair {len(rows)}/48 {day.instance_id} r{replicate}", flush=True)
        report = screen_gate(rows)
        if ({str(p): sha(p) for p in inputs} != input_sha
                or {str(p): sha(p) for p in sources} != source_sha
                or time.time() >= NO_NEW_COMPUTE):
            raise ValueError("Original input/source/time gate changed")
        report.update(input_sha256=input_sha, source_sha256=source_sha,
                      elapsed_seconds=time.time() - EPOCH,
                      gate_rows=48, training_started=False,
                      validation_days_read=False)
        atomic_json(output / "gate_report.json", report)
        summary.update(status="gate_passed" if report["passed"] else "gate_failed_no_training",
                       gate_passed=report["passed"], gate_report_sha256=sha(output / "gate_report.json"),
                       safety_verified=True, pairs_completed=48)
        atomic_json(output / "summary.json", summary)
        return report
    except BaseException as error:
        summary.update(status="failed_no_comparison", complete=False,
                       gate_passed=False, error=f"{type(error).__name__}: {error}",
                       elapsed_seconds=time.time() - EPOCH)
        atomic_json(output / "summary.json", summary)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(run_gate(args.root), ensure_ascii=False), flush=True)
