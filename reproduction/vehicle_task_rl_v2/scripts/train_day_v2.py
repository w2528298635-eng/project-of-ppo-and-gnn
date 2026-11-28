"""Only the approved new day-v2 run; persistent parent session, no detached process."""
import argparse
import json
from pathlib import Path
import pickle
import torch

from vehicle_task_rl.config import ExperimentConfig, seed_everything
from vehicle_task_rl.synthetic.day_audit import require_day_data_approval
from vehicle_task_rl.synthetic.day_settings import DayDataSettings
from vehicle_task_rl.synthetic.sources import hash_inputs
from vehicle_task_rl.training.day_entrypoint import RunLock, validate_run_paths, verify_probe_choice
from vehicle_task_rl.training.day_evaluation import evaluate_day_v2
from vehicle_task_rl.training.day_smoke import smoke_config
from vehicle_task_rl.training.day_trainer import DayTrainer, _write


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=Path('configs/train_day_v2.yaml'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--resume', type=Path)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--smoke-tag', default='')
    p.add_argument('--no-evaluation', action='store_true')
    a = p.parse_args()
    if a.smoke_tag and not a.smoke:
        p.error('--smoke-tag requires --smoke')
    cfg = ExperimentConfig.load(a.config)
    settings = DayDataSettings.load(Path(cfg.improvement['day_data_config']))
    approval = require_day_data_approval(cfg.processed_dir, settings)
    verify_probe_choice(cfg, approval)
    if a.smoke:
        cfg = smoke_config(cfg, a.smoke_tag or 'preflight')
    validate_run_paths(cfg, a.resume, smoke=a.smoke)
    with RunLock(cfg.results_dir, resume=a.resume is not None):
        seed_everything(cfg.seed)
        trainer = DayTrainer(cfg, a.device, a.resume, smoke=a.smoke)
        if a.smoke:
            folder = cfg.results_dir / 'inputs'
            folder.mkdir(exist_ok=True)
            for instance in [*trainer.training_instances, *trainer.validation_instances, *trainer._final_instances()]:
                path, payload = folder / f'{instance.instance_id}.pkl', pickle.dumps(instance, protocol=5)
                if path.exists() and path.read_bytes() != payload:
                    raise ValueError('independent smoke input bytes changed')
                if not path.exists():
                    path.write_bytes(payload)
            before = hash_inputs({p.name: p for p in folder.glob('*.pkl')})
        result = trainer.train()
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
        if not a.no_evaluation and (cfg.checkpoints_dir / 'best_validation.pt').is_file():
            evaluate_day_v2(trainer, limit_seconds=900 if a.smoke else 7200)
        if a.smoke:
            after = hash_inputs({p.name: p for p in folder.glob('*.pkl')})
            if after != before:
                raise ValueError('smoke input bytes changed during train/evaluation')
            _write(cfg.results_dir / 'smoke_input_hashes.json', {'hashes': after, 'identical': True,
                'interpretation': '独立8/12/16/20单烟测；不是正式性能或收敛证据。'})


if __name__ == '__main__':
    main()
