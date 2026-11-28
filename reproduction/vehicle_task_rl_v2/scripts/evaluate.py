"""Evaluate a checkpoint against ECT and repeated random reference policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from vehicle_task_rl.config import ExperimentConfig, seed_everything
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.evaluation import (
    evaluate_ect,
    evaluate_policy,
    evaluate_random,
    summarize_metrics,
)
from vehicle_task_rl.graph.state_graph import build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from vehicle_task_rl.training.checkpoint import load_checkpoint
from vehicle_task_rl.training.trainer import load_all_instances, load_feature_schema, load_instances


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("all", "train", "validation", "test"), default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--random-rollouts", type=int, default=20)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    cfg = ExperimentConfig.load(args.config)
    seed = cfg.seed if args.seed is None else args.seed
    seed_everything(seed)
    device = torch.device(args.device)
    instances = (
        load_all_instances(cfg.processed_dir)
        if args.split == "all"
        else load_instances(cfg.processed_dir, args.split)
    )
    if not instances:
        raise ValueError(f"split {args.split!r} has no instances")
    schema, _, _ = load_feature_schema(cfg.processed_dir / "normalization.json")
    probe_env = VehicleTaskEnv(cfg.balance_lambda)
    probe_observation = probe_env.reset(instances[0])
    probe = build_state_graph(instances[0], probe_observation, schema, cfg.top_k,
                              action_time_features=cfg.action_time_features)
    model = HeteroActorCritic(
        probe.vehicle_x.shape[1],
        probe.task_x.shape[1],
        cfg.ppo.hidden_size,
        cfg.ppo.message_passing_layers,
        candidate_feature_size=probe.candidate_attr.shape[1],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.ppo.learning_rate)
    metadata = load_checkpoint(args.checkpoint, model, optimizer, device=device)
    objective_options = dict(balance_lambda=cfg.balance_lambda,
                             reward_scale_min=cfg.improvement.get("reward_scale_min"))

    ppo_frame = evaluate_policy(
        model,
        instances,
        schema,
        top_k=cfg.top_k,
        device=device,
        deterministic=True,
        **objective_options,
    )
    combined = pd.concat(
        [
            ppo_frame,
            evaluate_ect(instances, **objective_options),
            evaluate_random(instances, rollouts=args.random_rollouts, seed=seed, **objective_options),
        ],
        ignore_index=True,
    )
    summary = summarize_metrics(combined)

    output_dir = (args.output_dir or cfg.results_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / f"{args.split}_metrics.csv"
    summary_path = output_dir / f"{args.split}_summary.csv"
    combined.to_csv(metrics_path, index=False)
    summary.to_csv(summary_path, index=False)

    json_path = output_dir / "summary.json"
    payload = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
    payload[args.split] = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_update": int(metadata["update"]),
        "best_training_score": float(metadata["best_training_score"]),
        "seed": seed,
        "instance_count": len(instances),
        "random_rollouts": args.random_rollouts,
        "policies": summary.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
