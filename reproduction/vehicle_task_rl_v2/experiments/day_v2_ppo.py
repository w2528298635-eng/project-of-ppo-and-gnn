"""Explicit BC-weight transfer to a separately budgeted, strictly resumable PPO stage.

The sealed src and BC checkpoints remain unchanged. This is NOT an old-run resume.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from vehicle_task_rl.config import ExperimentConfig, seed_everything
from vehicle_task_rl.env.day_guard import GUARD_VERSION
from vehicle_task_rl.synthetic.budget import RunBudget
from vehicle_task_rl.synthetic.day_audit import load_day_instances, require_day_data_approval
from vehicle_task_rl.synthetic.day_settings import DayDataSettings
from vehicle_task_rl.training.day_entrypoint import RunLock, verify_probe_choice
from vehicle_task_rl.training.day_evaluation import evaluate_day_v2, _validate_rows
from vehicle_task_rl.training.day_smoke import smoke_config
from vehicle_task_rl.training.day_trainer import DayTrainer, _fingerprint, _write
from vehicle_task_rl.training.teachers import TeacherSchedule

PARENT_HASH = '4f97e83239c3b13a4075bfa3c6c9b6e92fff3e97029ada83d998ad27757efeb3'
PARENT_CONFIG_HASH = '1769e58eb5e442a549a2d562d2806a1c544b6518674e99155cbddf65f3570736'
RUN = 'real_template_day_v2_ppo_20261006'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage_config(parent):
    return replace(parent, results_dir=parent.project_root / 'results' / RUN,
                   checkpoints_dir=parent.project_root / 'checkpoints' / RUN,
                   improvement={**parent.improvement, 'pretrain_epochs': 0})


class PPOStageTrainer(DayTrainer):
    def __init__(self, cfg, device, resume=None, *, smoke=False, parent_cfg=None, parent_hash=None):
        self.parent_identity = None
        self.expected_parent_cfg, self.expected_parent_hash = parent_cfg, parent_hash
        if resume is not None and (parent_cfg is None or parent_hash is None):
            raise ValueError('resume requires independently approved parent identity')
        self.entry_hash = sha(__file__)
        super().__init__(cfg, device, resume=resume, smoke=smoke)
        if self.pretrain_epochs != 0:
            raise ValueError('PPO stage must disable repeated BC')

    def _checkpoint_metadata(self, *args, **kwargs):
        return {**super()._checkpoint_metadata(), 'ppo_stage_entry_hash': self.entry_hash,
                'ppo_stage_parent': self.parent_identity}

    def _verify_stage_metadata(self, path):
        payload = torch.load(path, map_location='cpu', weights_only=False)
        m = payload['metadata']
        manifest = json.loads((self.cfg.results_dir / 'stage_manifest.json').read_text(encoding='utf-8'))
        source = self.expected_parent_cfg.checkpoints_dir / 'best_validation.pt'
        if sha(source) != self.expected_parent_hash:
            raise ValueError('approved parent checkpoint hash changed')
        parent_m = torch.load(source, map_location='cpu', weights_only=False)['metadata']
        approved = {'checkpoint': str(source.resolve()), 'sha256': self.expected_parent_hash,
            'config_hash': self.expected_parent_cfg.normalized_hash,
            'bc_epochs_completed': parent_m['bc_cursor']['epoch'], 'ppo_updates': 0,
            'validation_total_tardiness': float(parent_m['best_training_score'])}
        if (m.get('ppo_stage_entry_hash') != self.entry_hash or
                manifest.get('entry_hash') != self.entry_hash or
                manifest.get('target_config_hash') != self.cfg.normalized_hash or
                manifest.get('parent') != approved or
                m.get('ppo_stage_parent') != manifest.get('parent') or
                sha(manifest['parent']['checkpoint']) != manifest['parent']['sha256'] or
                any(not torch.isfinite(v).all() for v in payload['model_state'].values())):
            raise ValueError('PPO stage parent/entry/config/finite-weight verification failed')
        self.parent_identity = manifest['parent']
        return payload

    def _restore(self, path):
        self._verify_stage_metadata(path)
        super()._restore(path)  # all original code/data/config/budget/teacher/cursor/RNG checks
        if self.phase not in {'ppo', 'complete'} or self.bc_cursor.epoch != 0:
            raise ValueError('PPO stage cannot resume imitation or teacher generation')

    def _load_best_weights(self):
        self._verify_stage_metadata(self.cfg.checkpoints_dir / 'best_validation.pt')
        super()._load_best_weights()

    def warmstart(self, parent_cfg, path, expected_hash):
        self.expected_parent_cfg, self.expected_parent_hash = parent_cfg, expected_hash
        expected_cfg = replace(parent_cfg, results_dir=self.cfg.results_dir,
            checkpoints_dir=self.cfg.checkpoints_dir,
            improvement={**parent_cfg.improvement, 'pretrain_epochs': 0})
        if self.smoke:
            expected_cfg = replace(expected_cfg, runtime=self.cfg.runtime,
                evaluation={'every_updates': 1}, improvement={**expected_cfg.improvement,
                'total_updates': 2, 'episodes_per_update': 2})
        if expected_cfg.normalized_hash != self.cfg.normalized_hash:
            raise ValueError('PPO transfer allows only new paths and zero BC; hyperparameters must stay fixed')
        path = Path(path).resolve()
        if path != (parent_cfg.checkpoints_dir / 'best_validation.pt').resolve() or sha(path) != expected_hash:
            raise ValueError('parent best-validation checkpoint SHA/path mismatch')
        payload = torch.load(path, map_location='cpu', weights_only=False)
        m = payload['metadata']
        expected = {**self.provenance, 'config_hash': parent_cfg.normalized_hash,
            'day_version': 2, 'day_smoke': False, 'guard_version': GUARD_VERSION,
            'day_horizon_min': self.day_settings.day_horizon_min,
            'dataset_approval': self.data_approval,
            'instance_fingerprint': _fingerprint(load_day_instances(parent_cfg.processed_dir, 'train')),
            'validation_fingerprint': _fingerprint(load_day_instances(parent_cfg.processed_dir, 'validation'))}
        if (any(m.get(k) != v for k, v in expected.items()) or m.get('update') != 0 or
                m.get('phase') != 'imitation' or m.get('teacher_cursor') != len(load_day_instances(parent_cfg.processed_dir, 'train')) or
                not 0 < m['bc_cursor']['epoch'] <= parent_cfg.improvement['pretrain_epochs'] or
                not np.isfinite(m['best_training_score']) or
                any(not torch.isfinite(v).all() for v in payload['model_state'].values())):
            raise ValueError('parent checkpoint model/data/code/config/validation/BC verification failed')
        self.model.load_state_dict(payload['model_state'], strict=True)
        if sha(path) != expected_hash:
            raise ValueError('parent changed during transfer')
        self.parent_identity = {'checkpoint': str(path), 'sha256': expected_hash,
            'config_hash': parent_cfg.normalized_hash, 'bc_epochs_completed': m['bc_cursor']['epoch'],
            'ppo_updates': 0, 'validation_total_tardiness': float(m['best_training_score'])}
        if self.smoke:
            # Only independent tiny smoke days require their own replayable certificates.
            self._initialize_teachers()
        else:
            self.teachers = {k: TeacherSchedule.from_dict(v) for k, v in m['teacher_pool'].items()}
            if set(self.teachers) != {i.instance_id for i in self.training_instances}:
                raise ValueError('parent teacher coverage differs from training data')
            self.teacher_cursor = len(self.training_instances)
        self.phase = 'ppo'
        _write(self.cfg.results_dir / 'stage_manifest.json', {'parent': self.parent_identity,
            'target_config_hash': self.cfg.normalized_hash, 'entry_hash': self.entry_hash,
            'weights_only_transfer': True, 'optimizer_reset': True, 'repeated_bc': False,
            'training_limit_seconds': self.budget.limit, 'evaluation_limit_seconds': 900 if self.smoke else 7200})
        score = self._monitor()  # validation-only update0 best; no test selection
        if not self.smoke and not np.isclose(score, m['best_training_score'], rtol=0, atol=1e-6):
            raise ValueError('transferred update0 validation score differs from approved parent')
        self.no_improvement = 0
        self._save()
        self._log('ppo_stage_warmstart', parent=self.parent_identity, optimizer_reset=True,
                  repeated_bc=False, initial_validation_total_tardiness=score)


def verify_parent_completion(cfg):
    summary = json.loads((cfg.results_dir / 'evaluation_summary.json').read_text(encoding='utf-8'))
    if (summary['status'] != 'complete' or summary['rows'] != 315 or summary['completed_instances'] != 45 or
            summary['missing_ids'] or summary['frozen']['model_hash'] != PARENT_HASH or
            (cfg.results_dir / 'run.lock').exists()):
        raise ValueError('parent evaluation incomplete/changed/still locked')
    frame = pd.read_csv(cfg.results_dir / 'final_comparison.csv')
    instances = load_day_instances(cfg.processed_dir, 'test')
    _validate_rows(frame, instances)
    require_complete_coverage(frame, instances)
    if sha(cfg.checkpoints_dir / 'best_validation.pt') != PARENT_HASH:
        raise ValueError('parent frozen checkpoint changed')


def require_complete_coverage(frame, instances):
    if len(frame) != 7 * len(instances) or set(frame.instance_id) != {i.instance_id for i in instances}:
        raise ValueError('actual parent CSV must cover every test day, not just a stale summary')


def check_fresh_stage(cfg):
    if any((cfg.results_dir / n).exists() for n in ('training_budget.json', 'stage_manifest.json', 'training_summary.json')):
        raise ValueError('existing PPO stage requires explicit resume; never reset budget')
    if any(cfg.checkpoints_dir.glob('*.pt')):
        raise ValueError('existing PPO checkpoint requires explicit resume')


def prepare_stage_budget(cfg, *, resume, evaluate_only):
    path = cfg.results_dir / 'training_budget.json'
    if resume:
        if not path.is_file() or not (cfg.results_dir / 'stage_manifest.json').is_file():
            raise ValueError('resume cumulative accounting/manifest lost; cannot recreate')
    else:
        check_fresh_stage(cfg)
    budget = RunBudget(path, cfg.runtime.max_stage_wall_hours * 3600)
    if resume:
        checkpoint = cfg.checkpoints_dir / 'latest.pt'
        if not checkpoint.is_file():
            raise ValueError('resume checkpoint missing')
        metadata = torch.load(checkpoint, map_location='cpu', weights_only=False)['metadata']
        elapsed = metadata.get('budget_elapsed_seconds')
        if (not isinstance(elapsed, (int, float)) or not np.isfinite(elapsed) or elapsed < 0 or
                metadata.get('budget_limit_seconds') != budget.limit or
                budget.elapsed_seconds() + 1e-6 < elapsed):
            raise ValueError('resume cumulative budget rolled back before startup; accounting unchanged')
    if not evaluate_only:
        budget.begin_session()
    return budget


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('configs/train_day_v2_ppo.yaml'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--resume', type=Path)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--smoke-tag', default='preflight')
    p.add_argument('--preflight-pause', action='store_true', help='smoke only: checkpoint after update1 for actual restart')
    p.add_argument('--evaluate-only', action='store_true', help='resume required; terminal training summary only')
    a = p.parse_args()
    cfg = ExperimentConfig.load(a.config)
    parent = ExperimentConfig.load(cfg.project_root / 'configs/train_day_v2.yaml')
    if parent.normalized_hash != PARENT_CONFIG_HASH or cfg.normalized_hash != stage_config(parent).normalized_hash:
        raise ValueError('approved parent/target configuration differs')
    if a.smoke:
        cfg = smoke_config(cfg, a.smoke_tag)
        cfg = replace(cfg, improvement={**cfg.improvement, 'pretrain_epochs': 0})
    if a.preflight_pause and (not a.smoke or a.resume):
        p.error('--preflight-pause only on new smoke stage')
    if a.evaluate_only and not a.resume:
        p.error('--evaluate-only requires this stage latest.pt')
    if a.resume and a.resume.resolve() != (cfg.checkpoints_dir / 'latest.pt').resolve():
        raise ValueError('resume requires this PPO stage latest.pt')
    with RunLock(cfg.results_dir, resume=a.resume is not None):
        # Recheck state under the exclusive lock, BEFORE any accounting write.
        budget = prepare_stage_budget(cfg, resume=a.resume is not None, evaluate_only=a.evaluate_only)
        try:
            verify_parent_completion(parent)
            approval = require_day_data_approval(parent.processed_dir, DayDataSettings.load(Path(parent.improvement['day_data_config'])))
            verify_probe_choice(parent, approval)  # same PPO dimensions/batch/scale
            seed_everything(cfg.seed)
            trainer = PPOStageTrainer(cfg, a.device, a.resume, smoke=a.smoke,
                                      parent_cfg=parent, parent_hash=PARENT_HASH)
            if a.resume is None:
                trainer.warmstart(parent, parent.checkpoints_dir / 'best_validation.pt', PARENT_HASH)
            summary_path = cfg.results_dir / 'training_summary.json'
            if a.evaluate_only:
                summary = json.loads(summary_path.read_text(encoding='utf-8'))
                if (summary['status'] not in {'complete', 'time_limit', 'early_stopped'} or
                        summary['updates'] != trainer.global_update or
                        summary['dataset_approval'] != trainer.data_approval):
                    raise ValueError('evaluation-only requires matching terminal PPO summary')
            elif a.preflight_pause:
                trainer._ppo_update()
                trainer.budget.close_session()
                trainer._save()
                return
            else:
                if summary_path.exists() and json.loads(summary_path.read_text(encoding='utf-8'))['status'] == 'time_limit':
                    raise ValueError('PPO budget terminal; only --evaluate-only may continue')
                trainer.train()
            evaluate_day_v2(trainer, limit_seconds=900 if a.smoke else 7200)
        finally:
            # Reload shared budget state: trainer owns begin/close after construction.
            current = RunBudget(budget.path, budget.limit)
            if current.state['session_start_utc'] is not None:
                current.close_session()


if __name__ == '__main__':
    main()
