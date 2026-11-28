"""Bounded16/32 train-state probe; record evidence, never rewrite training config."""
import argparse
import json
from pathlib import Path
import torch

from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.synthetic.day_audit import checked_path
from vehicle_task_rl.synthetic.sources import hash_inputs
from vehicle_task_rl.training.day_probe import probe_day_training
from vehicle_task_rl.training.day_trainer import _write


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=Path('configs/train_day_v2.yaml'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    cfg = ExperimentConfig.load(a.config)
    output = a.output or cfg.project_root / 'diagnostics/day_v2_20261005/day_probe_raw.json'
    if not output.resolve().is_relative_to((cfg.project_root / 'diagnostics').resolve()):
        raise ValueError('probe evidence must remain in project diagnostics')
    torch.set_num_threads(int(cfg.improvement.get('cpu_threads', 2)))
    manifest = json.loads((cfg.processed_dir / 'manifest.json').read_text(encoding='utf-8'))
    files = {name: checked_path(cfg.processed_dir, name) for name in manifest['files']}
    files['manifest.json'] = cfg.processed_dir / 'manifest.json'
    files.update({f'checkpoint:{x.name}': x for x in cfg.checkpoints_dir.glob('*.pt')})
    budget = cfg.results_dir / 'training_budget.json'
    if budget.exists():
        files['training_budget'] = budget
    before = hash_inputs(files)
    try:
        result = probe_day_training(cfg, a.device)
        if hash_inputs(files) != before:
            raise ValueError('probe changed dataset/checkpoint/training budget bytes')
        _write(output, {**result, 'protected_probe_file_hashes': before})
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    except Exception as exc:
        _write(output.with_name(output.stem + '_error.json'), {'error_type': type(exc).__name__, 'error': str(exc)})
        raise


if __name__ == '__main__':
    main()
