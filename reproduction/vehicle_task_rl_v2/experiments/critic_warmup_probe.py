"""Authorized fixed critic-only diagnostic. No policy optimization path."""
import argparse
import json
import os
from pathlib import Path
# Must precede the first possible CUDA context initialization.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from experiments.critic_probe.runner import ProbeRunner

RUN = 'critic_warmup_probe_20261006'
FORMAL_CONFIG = {
    'run': RUN, 'config_path': f'configs/{RUN}.json',
    'results_dir': f'results/{RUN}', 'checkpoints_dir': f'checkpoints/{RUN}',
    'cache_dir': f'diagnostics/{RUN}/trajectories', 'snapshots_dir': f'snapshots/{RUN}',
    'parent_hash': '4f97e83239c3b13a4075bfa3c6c9b6e92fff3e97029ada83d998ad27757efeb3',
    'parent_config_hash': '1769e58eb5e442a549a2d562d2806a1c544b6518674e99155cbddf65f3570736',
    'data_hash': 'b3cb4bc61882594bc714896aa253cfab47551c02fa3c8ea351fe3e08bbaa7d06',
    'seed': 20261006, 'limit_seconds': 3600, 'epochs': 10, 'learning_rate': 3e-5,
    'batch_size': 32, 'max_grad_norm': .5}


def validate_config(config, root):
    if config != FORMAL_CONFIG:
        raise ValueError('Unapproved diagnostic configuration')
    root = Path(root).resolve()
    for name in ('results_dir', 'checkpoints_dir', 'cache_dir', 'snapshots_dir', 'config_path'):
        declared = root / config[name]
        target = declared.resolve()
        if not target.is_relative_to(root) or target == root or target != declared.absolute():
            raise ValueError('Diagnostic configuration escapes project')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(FORMAL_CONFIG['config_path']))
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--finish-only', action='store_true', help='repair final publication only; never fit')
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    config = json.loads(args.config.read_text(encoding='utf-8'))
    validate_config(config, root)
    if args.config.resolve() != (root / FORMAL_CONFIG['config_path']).resolve():
        raise ValueError('Use the approved diagnostic config path')
    ProbeRunner({**config, 'project_root': str(root)}, args.device, args.resume, finish_only=args.finish_only).run()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
