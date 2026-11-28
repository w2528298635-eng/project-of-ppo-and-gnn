"""Prepare deterministic daily instances from read-only Waigaoqiao sources."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from vehicle_task_rl.config import ExperimentConfig, seed_everything
from vehicle_task_rl.data.prepare import prepare_dataset


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = ExperimentConfig.load(args.config)
    seed_everything(cfg.seed)
    manifest = prepare_dataset(cfg)
    print(json.dumps(asdict(manifest), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
