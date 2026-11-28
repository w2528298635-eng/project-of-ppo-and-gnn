"""Start an isolated, resumable full-day imitation/self-improvement PPO run."""

import argparse
import json
import re
from dataclasses import replace
from pathlib import Path

from vehicle_task_rl.config import ExperimentConfig, seed_everything
from vehicle_task_rl.training.improved import ImprovedTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/train_improved.yaml"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name) is None:
        parser.error("run name must contain only letters, digits, underscores or hyphens")
    cfg = ExperimentConfig.load(args.config)
    cfg = replace(cfg, seed=cfg.seed if args.seed is None else args.seed,
                  results_dir=cfg.results_dir / args.run_name,
                  checkpoints_dir=cfg.checkpoints_dir / args.run_name)
    if args.smoke:
        settings = dict(cfg.improvement)
        settings.update(pretrain_epochs=2, pretrain_evaluate_every=1, total_updates=2,
                        episodes_per_update=2, pretrain_examples_per_day=8,
                        refresh_every_updates=1, refresh_days=1, refresh_samples=2,
                        refresh_examples_per_day=8, final_samples=2)
        cfg = replace(cfg, improvement=settings, evaluation={"every_updates": 1},
                      runtime=replace(cfg.runtime, checkpoint_every_updates=1))
    if args.resume is None and ((cfg.results_dir / "training_metrics.jsonl").exists()
                                or (cfg.checkpoints_dir / "latest.pt").exists()):
        raise FileExistsError("run already exists; choose a new run name or resume its checkpoint")
    seed_everything(cfg.seed)
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    (cfg.results_dir / "effective_config.json").write_text(
        json.dumps(cfg.normalized_dict(), ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(ImprovedTrainer(cfg, args.device, args.resume, smoke=args.smoke).train(),
                     ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
