"""Train the relational GNN policy with PPO."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from vehicle_task_rl.config import ExperimentConfig, seed_everything
from vehicle_task_rl.training.trainer import Trainer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run-name")
    args = parser.parse_args()
    cfg = ExperimentConfig.load(args.config)
    if args.seed is not None:
        cfg = dataclasses.replace(cfg, seed=args.seed)
    if args.run_name:
        cfg = dataclasses.replace(
            cfg,
            results_dir=cfg.results_dir / args.run_name,
            checkpoints_dir=cfg.checkpoints_dir / args.run_name,
        )
    seed_everything(cfg.seed)
    summary = Trainer(cfg, args.device, args.resume).train()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
