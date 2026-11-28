"""Measure one full deterministic in-sample pass before long training."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from vehicle_task_rl.config import ExperimentConfig, seed_everything
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.evaluation import evaluate_policy
from vehicle_task_rl.graph.state_graph import build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from vehicle_task_rl.training.trainer import load_all_instances, load_feature_schema


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = ExperimentConfig.load(args.config)
    seed_everything(cfg.seed)
    schema, _, _ = load_feature_schema(cfg.processed_dir / "normalization.json")
    instances = load_all_instances(cfg.processed_dir)
    env = VehicleTaskEnv()
    observation = env.reset(instances[0])
    graph = build_state_graph(instances[0], observation, schema, cfg.top_k)
    model = HeteroActorCritic(
        graph.vehicle_x.shape[1], graph.task_x.shape[1], cfg.ppo.hidden_size, cfg.ppo.message_passing_layers
    ).to(args.device)
    started = time.perf_counter()
    frame = evaluate_policy(
        model, instances, schema, top_k=cfg.top_k, device=args.device, deterministic=True
    )
    elapsed = time.perf_counter() - started
    payload = {"seconds": elapsed, "tasks": int(frame.task_count.sum()), "instances": len(frame)}
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
