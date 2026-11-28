"""Resume only this frozen test comparison; never start additional training."""
import argparse
import json
from pathlib import Path

from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.synthetic.day_audit import require_day_data_approval
from vehicle_task_rl.synthetic.day_settings import DayDataSettings
from vehicle_task_rl.training.day_entrypoint import RunLock, validate_run_paths, verify_probe_choice
from vehicle_task_rl.training.day_evaluation import evaluate_day_v2
from vehicle_task_rl.training.day_trainer import DayTrainer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=Path('configs/train_day_v2.yaml'))
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    cfg = ExperimentConfig.load(a.config)
    resume = cfg.checkpoints_dir / 'latest.pt'
    validate_run_paths(cfg, resume)
    settings = DayDataSettings.load(Path(cfg.improvement['day_data_config']))
    verify_probe_choice(cfg, require_day_data_approval(cfg.processed_dir, settings))
    with RunLock(cfg.results_dir, resume=True):
        trainer = DayTrainer(cfg, a.device, resume)
        if trainer.phase == 'complete':
            trainer.train()  # Idempotent finalization only: no training or new budget.
        elif not (cfg.results_dir / 'training_summary.json').is_file():
            raise ValueError('training has not ended; do not bypass training recovery')
        evaluate_day_v2(trainer, limit_seconds=7200)


if __name__ == '__main__':
    main()
