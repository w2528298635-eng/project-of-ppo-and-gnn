"""Full-day PPO rollout and evaluation helpers for the sealed V3.2 cohort."""

import math

import numpy as np
import torch

from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.rebuild.v3_graph import (
    V3GraphSchema,
    build_state_graph_template,
    build_v3_state_graph,
)
from vehicle_task_rl.rebuild.v3_micro_ppo import MicroEntry


def collect_v32_rollout(model, days, schema: V3GraphSchema, *,
                        rng: np.random.Generator, device: str,
                        should_stop=lambda: False):
    """Collect complete on-policy days; 720 minutes is measured, not a cutoff."""
    if not days:
        raise ValueError("V3.2 rollout requires at least one TRAIN day")
    order = list(days)
    rng.shuffle(order)
    entries, day_metrics = [], []
    model.eval()
    with torch.no_grad():
        for day in order:
            if should_stop():
                raise TimeoutError("V3.2 rollout stopped before starting a day")
            env = VehicleTaskEnv(balance_lambda=0.0, reward_scale_min=720.0,
                                 day_horizon_min=None)
            observation = env.reset(day)
            template = build_state_graph_template(day, schema.base)
            episode_entries = []
            total_tardiness = 0.0
            max_completion = 0.0
            for _ in range(day.n_tasks):
                graph = build_v3_state_graph(day, observation, schema, template=template)
                actions = env.feasible_actions()
                if not np.array_equal(graph.base.action_pairs, actions):
                    raise ValueError("V3.2 graph action support differs from environment")
                logits, value = model(graph.to(device))
                if not torch.isfinite(logits).all() or not torch.isfinite(value):
                    raise FloatingPointError("nonfinite V3.2 model output")
                action = int(torch.distributions.Categorical(logits=logits).sample().item())
                observation, reward, done, info = env.step(action)
                total_tardiness += float(info["tardiness_min"])
                max_completion = max(max_completion, float(info["completion_min"]))
                episode_entries.append(MicroEntry(
                    graph, action, logits.detach().cpu().float(), float(value),
                    float(reward), bool(done)))
            if (not episode_entries[-1].done or
                    sum(entry.done for entry in episode_entries) != 1 or
                    not math.isclose(total_tardiness,
                                     -sum(entry.reward for entry in episode_entries) * 720.0,
                                     abs_tol=1e-6)):
                raise ValueError("V3.2 terminal reward differs from total tardiness")
            entries.extend(episode_entries)
            day_metrics.append({"instance_id": day.instance_id,
                                "tardiness_min": total_tardiness,
                                "max_completion_min": max_completion,
                                "within_720": max_completion <= 720.0})
    return entries, day_metrics


def greedy_v32_evaluate(model, days, schema: V3GraphSchema, *, device: str,
                        should_stop=lambda: False):
    """Evaluate complete greedy schedules without a 720-minute action guard."""
    if not days:
        raise ValueError("V3.2 evaluation requires at least one DEVELOPMENT day")
    results = []
    model.eval()
    with torch.no_grad():
        for day in days:
            if should_stop():
                raise TimeoutError("V3.2 evaluation stopped before starting a day")
            env = VehicleTaskEnv(balance_lambda=0.0, reward_scale_min=720.0,
                                 day_horizon_min=None)
            observation = env.reset(day)
            template = build_state_graph_template(day, schema.base)
            total_tardiness, max_completion, done = 0.0, 0.0, False
            for _ in range(day.n_tasks):
                graph = build_v3_state_graph(day, observation, schema, template=template)
                if not np.array_equal(graph.base.action_pairs, env.feasible_actions()):
                    raise ValueError("V3.2 eval graph action support differs from environment")
                logits, _value = model(graph.to(device))
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("nonfinite V3.2 evaluation logits")
                action = int(logits.argmax().item())
                observation, _reward, done, info = env.step(action)
                total_tardiness += float(info["tardiness_min"])
                max_completion = max(max_completion, float(info["completion_min"]))
            if not done or not math.isfinite(total_tardiness):
                raise ValueError("incomplete or nonfinite V3.2 greedy schedule")
            results.append({"instance_id": day.instance_id,
                            "tardiness_min": total_tardiness,
                            "max_completion_min": max_completion,
                            "within_720": max_completion <= 720.0})
    return results


def summarize_v32_metrics(results):
    """Summarize full-day tardiness and the 720-minute rate as distinct metrics."""
    if not results:
        raise ValueError("cannot summarize an empty V3.2 evaluation")
    tardiness = np.asarray([row["tardiness_min"] for row in results], dtype=np.float64)
    if not np.isfinite(tardiness).all():
        raise FloatingPointError("nonfinite V3.2 tardiness metric")
    within = np.asarray([bool(row["within_720"]) for row in results], dtype=np.float64)
    return {"days": len(results),
            "mean_total_tardiness_min": float(tardiness.mean()),
            "median_total_tardiness_min": float(np.median(tardiness)),
            "p90_total_tardiness_min": float(np.quantile(tardiness, .9)),
            "within_720_rate": float(within.mean())}
