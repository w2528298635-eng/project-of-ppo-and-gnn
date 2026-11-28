"""Deterministic policy and reference-policy evaluation."""

from __future__ import annotations

import time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch

from vehicle_task_rl.baselines import ect_reference
from vehicle_task_rl.domain import DailyInstance
from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import (
    FeatureSchema,
    build_state_graph,
    build_state_graph_template,
)
from vehicle_task_rl.models.actor_critic import HeteroActorCritic


SUMMARY_METRICS = (
    "total_tardiness",
    "average_tardiness",
    "maximum_tardiness",
    "on_time_rate",
    "tardy_task_count",
    "makespan",
    "total_empty_travel",
    "final_imbalance",
    "episode_objective",
    "inference_seconds",
)


def summarize_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one mean/std row per policy from instance-level observations."""

    required = {"policy", *SUMMARY_METRICS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"evaluation frame is missing columns {sorted(missing)}")
    aggregations: dict[str, tuple[str, str]] = {
        "instance_count": ("policy", "size")
    }
    for metric in SUMMARY_METRICS:
        aggregations[f"{metric}_mean"] = (metric, "mean")
        aggregations[f"{metric}_std"] = (metric, "std")
    return frame.groupby("policy", sort=True).agg(**aggregations).reset_index()


def _objective(row: dict[str, float], instance: DailyInstance, *,
               balance_lambda: float = 0.05, reward_scale_min: float | None = None) -> float:
    scale = instance.n_tasks * instance.h_ref if reward_scale_min is None else reward_scale_min
    return -row["total_tardiness"] / scale - balance_lambda * row[
        "final_imbalance"
    ]


def _index_for_pair(env: VehicleTaskEnv, pair: tuple[int, int]) -> int:
    actions = env.feasible_actions()
    matches = np.flatnonzero(np.all(actions == np.asarray(pair), axis=1))
    if len(matches) != 1:
        raise RuntimeError(f"pair {pair} has {len(matches)} feasible-action matches")
    return int(matches[0])


def evaluate_policy(
    model: HeteroActorCritic,
    instances: list[DailyInstance],
    schema: FeatureSchema,
    *,
    top_k: int,
    device: torch.device | str,
    deterministic: bool = True,
    balance_lambda: float = 0.05,
    reward_scale_min: float | None = None,
) -> pd.DataFrame:
    was_training = model.training
    model.eval()
    rows = []
    with torch.no_grad():
        for instance in instances:
            started = time.perf_counter()
            env = VehicleTaskEnv(balance_lambda, reward_scale_min=reward_scale_min)
            observation = env.reset(instance)
            template = build_state_graph_template(instance, schema)
            done = False
            while not done:
                graph = build_state_graph(
                    instance,
                    observation,
                    schema,
                    top_k,
                    template=template,
                    action_time_features=getattr(model, "candidate_feature_size", 1) == 3,
                ).to(device)
                output = model.act(graph, deterministic=deterministic)
                observation, _, done, _ = env.step(_index_for_pair(env, output.action_pair))
            row = asdict(compute_metrics(env))
            row["episode_objective"] = _objective(row, instance, balance_lambda=balance_lambda,
                                                 reward_scale_min=reward_scale_min)
            row.update(
                instance_id=instance.instance_id,
                task_count=instance.n_tasks,
                policy="ppo_deterministic" if deterministic else "ppo_stochastic",
                inference_seconds=time.perf_counter() - started,
            )
            rows.append(row)
    model.train(was_training)
    return pd.DataFrame(rows)


def evaluate_ect(instances: list[DailyInstance], *, balance_lambda: float = 0.05,
                 reward_scale_min: float | None = None) -> pd.DataFrame:
    rows = []
    for instance in instances:
        started = time.perf_counter()
        reference = ect_reference(instance)
        env = VehicleTaskEnv(balance_lambda, reward_scale_min=reward_scale_min)
        env.reset(instance)
        for pair in reference.assignments:
            env.step(_index_for_pair(env, pair))
        row = asdict(compute_metrics(env))
        row["episode_objective"] = _objective(row, instance, balance_lambda=balance_lambda,
                                             reward_scale_min=reward_scale_min)
        row.update(
            instance_id=instance.instance_id,
            task_count=instance.n_tasks,
            policy="ect",
            inference_seconds=time.perf_counter() - started,
        )
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_random(
    instances: list[DailyInstance], *, rollouts: int, seed: int,
    balance_lambda: float = 0.05, reward_scale_min: float | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for rollout in range(rollouts):
        for instance in instances:
            started = time.perf_counter()
            env = VehicleTaskEnv(balance_lambda, reward_scale_min=reward_scale_min)
            env.reset(instance)
            done = False
            while not done:
                action_index = int(rng.integers(0, len(env.feasible_actions())))
                _, _, done, _ = env.step(action_index)
            row = asdict(compute_metrics(env))
            row["episode_objective"] = _objective(row, instance, balance_lambda=balance_lambda,
                                                 reward_scale_min=reward_scale_min)
            row.update(
                instance_id=instance.instance_id,
                task_count=instance.n_tasks,
                policy="random",
                rollout=rollout,
                inference_seconds=time.perf_counter() - started,
            )
            rows.append(row)
    return pd.DataFrame(rows)
