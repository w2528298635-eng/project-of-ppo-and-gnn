"""Shared initialization and pure-Actor evaluation for the 2026-11-22 study."""

from __future__ import annotations

import math

import numpy as np
import torch

from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.rebuild.v3_graph import (
    V3GraphSchema,
    build_v3_state_graph,
)
from vehicle_task_rl.rebuild.v3_model import V3ActorCritic
from vehicle_task_rl.rebuild.v32_action_critic import V32ActionCritic


def screen_gate(*, sampled_days: int, gate_days: int,
                diagnostic_pairs: int, pairwise_accuracy: float | None,
                complete_paths: bool, finite: bool,
                min_coverage: float = 0.05,
                min_diagnostic_pairs: int = 30) -> dict:
    """Apply the pre-registered TRAIN-only feasibility gate, failing closed."""

    if (sampled_days <= 0 or gate_days < 0 or gate_days > sampled_days
            or diagnostic_pairs < 0 or not complete_paths or not finite):
        return {"status": "stop_invalid_rollout"}
    coverage = gate_days / sampled_days
    if coverage < min_coverage:
        return {"status": "stop_low_gate_coverage", "gate_coverage": coverage}
    if diagnostic_pairs < min_diagnostic_pairs or pairwise_accuracy is None:
        return {"status": "stop_insufficient_diagnostic_pairs",
                "gate_coverage": coverage}
    if not math.isfinite(pairwise_accuracy) or not 0.0 <= pairwise_accuracy <= 1.0:
        return {"status": "stop_invalid_rollout", "gate_coverage": coverage}
    if pairwise_accuracy <= 0.50:
        return {"status": "stop_no_q_order_signal", "gate_coverage": coverage,
                "pairwise_accuracy": pairwise_accuracy}
    return {"status": "pass", "gate_coverage": coverage,
            "pairwise_accuracy": pairwise_accuracy,
            "diagnostic_pairs": diagnostic_pairs}


def build_arm_models(graph, *, seed: int, device: str | torch.device):
    """Build A/B/C/D with identical Actor/V-Critic and B/C/D Q starts."""

    if seed < 0:
        raise ValueError("seed must be non-negative")
    device = torch.device(device)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    backbone = V3ActorCritic(
        graph.base.vehicle_x.shape[1], graph.base.task_x.shape[1],
        graph.context.shape[1], hidden_size=128, layers=2)
    base_state = {name: tensor.detach().clone()
                  for name, tensor in backbone.state_dict().items()}
    models = {"A": backbone.to(device)}
    for arm in ("B", "C", "D"):
        arm_backbone = V3ActorCritic(
            graph.base.vehicle_x.shape[1], graph.base.task_x.shape[1],
            graph.context.shape[1], hidden_size=128, layers=2)
        arm_backbone.load_state_dict(base_state, strict=True)
        # Independent, matching initial Q heads; they are not copied from A.
        torch.manual_seed(seed + 1_000_003)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + 1_000_003)
        models[arm] = V32ActionCritic.from_backbone(arm_backbone).to(device)
    return models


def evaluate_actor_only(model, days, schema: V3GraphSchema, *,
                        device: str | torch.device,
                        should_stop=lambda: False) -> list[dict]:
    """Evaluate complete schedules using only the ordinary two-output Actor."""

    days = tuple(days)
    if not days:
        raise ValueError("actor-only evaluation requires at least one day")
    if any(day.split == DatasetSplit.TEST for day in days):
        raise PermissionError("TEST is sealed for this experiment")
    device = torch.device(device)
    rows = []
    model.eval()
    with torch.no_grad():
        for day in days:
            if should_stop():
                raise TimeoutError("actor-only evaluation stopped at day boundary")
            env = VehicleTaskEnv(balance_lambda=0.0, reward_scale_min=720.0,
                                 day_horizon_min=None)
            observation = env.reset(day)
            total_tardiness = 0.0
            max_completion = 0.0
            action_pairs = []
            done = False
            for _ in range(day.n_tasks):
                graph = build_v3_state_graph(day, observation, schema)
                legal = env.feasible_actions()
                if not np.array_equal(graph.base.action_pairs, legal):
                    raise ValueError("actor graph support differs from live legal actions")
                logits, value = model(graph.to(device))
                if (not torch.isfinite(logits).all()
                        or not torch.isfinite(value).all()):
                    raise FloatingPointError("nonfinite actor-only evaluation output")
                action = int(logits.argmax().item())
                pair = tuple(map(int, legal[action]))
                observation, _reward, done, info = env.step(action)
                action_pairs.append(pair)
                total_tardiness += float(info["tardiness_min"])
                max_completion = max(max_completion, float(info["completion_min"]))
            if (not done or len(action_pairs) != day.n_tasks
                    or not math.isfinite(total_tardiness)
                    or not math.isfinite(max_completion)):
                raise ValueError("actor-only evaluation produced an incomplete schedule")
            rows.append({
                "instance_id": day.instance_id,
                "total_tardiness_min": total_tardiness,
                "max_completion_min": max_completion,
                "within_720": max_completion <= 720.0,
                "completed": True,
                "action_pairs": action_pairs,
            })
    return rows
