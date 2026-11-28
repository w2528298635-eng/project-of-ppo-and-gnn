"""Load a checkpoint in a fresh process and verify exact repeated CPU metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from vehicle_task_rl.config import ExperimentConfig, seed_everything
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.evaluation import evaluate_policy
from vehicle_task_rl.graph.state_graph import build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from vehicle_task_rl.training.checkpoint import load_checkpoint
from vehicle_task_rl.training.trainer import load_all_instances, load_feature_schema


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    cfg = ExperimentConfig.load(args.config)
    seed_everything(cfg.seed)
    instances = load_all_instances(cfg.processed_dir)
    schema, _, _ = load_feature_schema(cfg.processed_dir / "normalization.json")
    env = VehicleTaskEnv(cfg.balance_lambda)
    observation = env.reset(instances[0])
    graph = build_state_graph(instances[0], observation, schema, cfg.top_k,
                              action_time_features=cfg.action_time_features)
    model = HeteroActorCritic(
        graph.vehicle_x.shape[1],
        graph.task_x.shape[1],
        cfg.ppo.hidden_size,
        cfg.ppo.message_passing_layers,
        candidate_feature_size=graph.candidate_attr.shape[1],
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.ppo.learning_rate)
    load_checkpoint(args.checkpoint, model, optimizer, device="cpu")
    objective_options = dict(balance_lambda=cfg.balance_lambda,
                             reward_scale_min=cfg.improvement.get("reward_scale_min"))
    first = evaluate_policy(
        model, instances, schema, top_k=cfg.top_k, device="cpu", deterministic=True, **objective_options
    )
    second = evaluate_policy(
        model, instances, schema, top_k=cfg.top_k, device="cpu", deterministic=True, **objective_options
    )
    columns = [column for column in first.columns if column != "inference_seconds"]
    pd.testing.assert_frame_equal(first[columns], second[columns], check_exact=True)
    print(f"verified exact repeated CPU metrics for {len(instances)} training instances")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
