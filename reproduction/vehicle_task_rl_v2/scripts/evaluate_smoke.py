"""Compare fixed in-sample training-monitor checkpoints with references."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from vehicle_task_rl.config import ExperimentConfig, seed_everything
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.evaluation import evaluate_ect, evaluate_policy, evaluate_random
from vehicle_task_rl.graph.state_graph import build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from vehicle_task_rl.training.checkpoint import load_checkpoint
from vehicle_task_rl.training.trainer import (
    fixed_training_subinstances,
    load_all_instances,
    load_feature_schema,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--random-rollouts", type=int, default=20)
    parser.add_argument("--stochastic-rollouts", type=int, default=5)
    args = parser.parse_args()
    cfg = ExperimentConfig.load(args.config)
    seed_everything(cfg.seed)
    schema, _, _ = load_feature_schema(cfg.processed_dir / "normalization.json")
    monitored = fixed_training_subinstances(
        load_all_instances(cfg.processed_dir),
        int(cfg.evaluation.get("max_tasks_per_instance", 20)),
    )
    frames = [evaluate_ect(monitored), evaluate_random(monitored, rollouts=args.random_rollouts, seed=cfg.seed)]
    probe_env = VehicleTaskEnv()
    probe_observation = probe_env.reset(monitored[0])
    probe = build_state_graph(monitored[0], probe_observation, schema, cfg.top_k)
    device = torch.device(args.device)
    for run in args.runs:
        model = HeteroActorCritic(
            probe.vehicle_x.shape[1],
            probe.task_x.shape[1],
            cfg.ppo.hidden_size,
            cfg.ppo.message_passing_layers,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.ppo.learning_rate)
        checkpoint = cfg.checkpoints_dir / run / "best_training.pt"
        load_checkpoint(checkpoint, model, optimizer, device=device)
        deterministic = evaluate_policy(
            model, monitored, schema, top_k=cfg.top_k, device=device, deterministic=True
        )
        deterministic["policy"] = f"ppo:{run}:deterministic"
        frames.append(deterministic)
        for rollout in range(args.stochastic_rollouts):
            stochastic = evaluate_policy(
                model, monitored, schema, top_k=cfg.top_k, device=device, deterministic=False
            )
            stochastic["policy"] = f"ppo:{run}:stochastic"
            stochastic["rollout"] = rollout
            frames.append(stochastic)
    combined = pd.concat(frames, ignore_index=True)
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(cfg.results_dir / "training_monitor_comparison.csv", index=False)
    summary = (
        combined.groupby("policy")
        .agg(
            count=("total_tardiness", "count"),
            tardiness_mean=("total_tardiness", "mean"),
            tardiness_std=("total_tardiness", "std"),
            objective_mean=("episode_objective", "mean"),
            objective_std=("episode_objective", "std"),
        )
        .reset_index()
    )
    summary.to_csv(cfg.results_dir / "training_monitor_comparison_summary.csv", index=False)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
