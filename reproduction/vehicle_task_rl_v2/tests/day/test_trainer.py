"""Isolated trainer boundary fixtures, not a formal data approval."""
from dataclasses import replace
import json
from pathlib import Path
import pickle
from types import SimpleNamespace

import pytest
import torch

from tests.env.test_scheduling import make_instance
from tests.graph.test_state_graph import schema
from vehicle_task_rl.baselines import ect_reference
from vehicle_task_rl.config import ExperimentConfig, PPOConfig, RuntimeConfig
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.synthetic.audit import write_json
from vehicle_task_rl.training.day_trainer import DayTrainer, TrainingBudgetExpired


@pytest.fixture
def trainer_config(tmp_path, monkeypatch):
    import vehicle_task_rl.training.day_trainer as module
    cfg = ExperimentConfig.for_test(tmp_path)
    root = tmp_path / 'data' / 'synthetic' / 'real_templates_day_v2'
    cfg.node_json.parent.mkdir(parents=True)
    cfg.node_json.write_text('[]')
    cfg.paths_json.write_text('{}')
    for split in DatasetSplit:
        folder = root / 'instances' / split.value
        folder.mkdir(parents=True)
        instance = replace(make_instance(), instance_id=f'{split.value}-0', split=split)
        (folder / 'day.pkl').write_bytes(pickle.dumps(instance, protocol=5))
    from vehicle_task_rl.synthetic.sources import hash_inputs
    records = [{'instance_id': f'{s.value}-0', 'split': s.value, 'task_count': 3, 'vehicle_count': 2,
                'instance_path': f'instances/{s.value}/day.pkl'} for s in DatasetSplit]
    write_json(root / 'manifest.json', {'records': records,
        'files': hash_inputs({r['instance_path']: root / r['instance_path'] for r in records})})
    s = schema()
    write_json(root / 'normalization.json', {'vehicle_categories': s.vehicle_categories, 'task_types': s.task_types,
                                           'continuous_mean': {}, 'continuous_std': {}})
    day_cfg = tmp_path / 'day.yaml'
    day_cfg.write_text('fixture')
    settings = SimpleNamespace(output_root=root, day_horizon_min=720., settings_hash='settings-fixture')
    monkeypatch.setattr(module.DayDataSettings, 'load', lambda p: settings)
    monkeypatch.setattr(module, 'require_day_data_approval', lambda r, s: {'dataset_seal': 'unit-test-fixture'})
    import numpy as np
    base = make_instance()
    scale = max(1., float(np.maximum(0, np.asarray(ect_reference(base).completion_min) -
                                    [t.due_min for t in base.tasks]).sum()))
    return replace(cfg, processed_dir=root,
                   results_dir=tmp_path / 'results' / 'real_template_day_v2_20261005',
                   checkpoints_dir=tmp_path / 'checkpoints' / 'real_template_day_v2_20261005',
                   action_time_features=True, balance_lambda=0,
                   ppo=PPOConfig(hidden_size=16, minibatch_size=2, optimization_epochs=1, learning_rate=3e-5, target_kl=.02),
                   runtime=RuntimeConfig(max_stage_wall_hours=.01), evaluation={'every_updates': 1},
                   improvement={'day_data_config': str(day_cfg), 'pretrain_epochs': 1, 'total_updates': 2,
                                'episodes_per_update': 1, 'cpu_threads': 1, 'reward_scale_min': scale,
                                'pretrain_learning_rate': 1e-4, 'final_learning_rate': 1e-5,
                                'final_entropy_coefficient': .001})


def test_trainer_uses_train_only_and_protected_episode(trainer_config, monkeypatch):
    import vehicle_task_rl.training.day_trainer as module
    calls = []
    original = module.load_instances
    def load(root, split):
        calls.append(split)
        return original(root, split)
    monkeypatch.setattr(module, 'load_instances', load)
    trainer = DayTrainer(trainer_config, 'cpu')
    assert set(calls) == {'train', 'validation'}
    assert all(i.split == DatasetSplit.TRAIN for i in trainer.training_instances)
    assert trainer._make_env().day_horizon_min == 720
    schedule, reward = trainer._policy_episode(trainer.training_instances[0], deterministic=True)
    assert len(schedule.action_pairs) == trainer.training_instances[0].n_tasks
    assert trainer._last_episode_diagnostics['day_feasible']
    result = trainer.train()
    assert result['updates'] == 2 and result['bc_epochs_completed'] == 1
    assert 'test' not in calls
    assert trainer.phase == 'complete'
    records = [json.loads(x) for x in trainer.metrics_path.read_text(encoding='utf-8').splitlines()]
    assert any(x['event'] == 'ppo_update' and x['optimized_transitions'] > 0 for x in records)
    assert not any('refresh' in x['event'] for x in records)


def test_budget_expiry_does_not_start_teacher_or_optimizer(trainer_config):
    trainer = DayTrainer(trainer_config, 'cpu')
    write_json(trainer.budget.path, {'limit_seconds': trainer.budget.limit, 'elapsed_seconds': trainer.budget.limit,
                                  'session_start_utc': None, 'sessions': 1})
    trainer.budget.state['elapsed_seconds'] = trainer.budget.limit
    before = [p.detach().clone() for p in trainer.model.parameters()]
    result = trainer.train()
    assert result['status'] == 'time_limit'
    assert trainer.teacher_cursor == trainer.global_update == trainer.bc_cursor.epoch == 0
    assert not trainer.optimizer.state
    for a, b in zip(before, trainer.model.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize('change', ['version', 'config', 'approval', 'code', 'budget', 'nonfinite_budget', 'negative_update'])
def test_resume_rejects_changed_provenance_or_lost_budget(trainer_config, change):
    trainer = DayTrainer(trainer_config, 'cpu')
    trainer.budget.begin_session()
    trainer._save()
    trainer.budget.close_session()
    path = trainer_config.checkpoints_dir / 'latest.pt'
    payload = torch.load(path, weights_only=False)
    m = payload['metadata']
    if change == 'version':
        m['day_version'] = 1
    elif change == 'config':
        m['config_hash'] = 'changed'
    elif change == 'approval':
        m['dataset_approval'] = {'dataset_seal': 'changed'}
    elif change == 'code':
        m['code_hashes'] = {'changed.py': '0' * 64}
    elif change == 'nonfinite_budget':
        m['budget_elapsed_seconds'] = float('nan')
    elif change == 'negative_update':
        m['update'] = -1
    else:
        m['budget_elapsed_seconds'] = 10000.
    torch.save(payload, path)
    with pytest.raises(ValueError, match='resume'):
        DayTrainer(trainer_config, 'cpu', path)


def test_policy_discards_partial_episode_at_budget_boundary(trainer_config, monkeypatch):
    trainer = DayTrainer(trainer_config, 'cpu')
    from vehicle_task_rl.algorithms.ppo import RolloutBuffer
    buffer = RolloutBuffer()
    calls = []
    def expired():
        calls.append(1)
        return len(calls) >= 3
    monkeypatch.setattr(trainer.budget, 'expired', expired)
    with pytest.raises(TrainingBudgetExpired):
        trainer._policy_episode(trainer.training_instances[0], buffer=buffer)
    assert len(buffer) == 0


def test_trainer_rejects_legacy_data_and_wrong_reward_scale(trainer_config):
    with pytest.raises(ValueError, match='day data'):
        DayTrainer(replace(trainer_config, processed_dir=trainer_config.processed_dir.with_name('real_templates_v1')), 'cpu')
    with pytest.raises(ValueError, match='reward scale'):
        DayTrainer(replace(trainer_config, improvement={**trainer_config.improvement, 'reward_scale_min': 99999}), 'cpu')


def test_complete_bc_epoch_checkpoint_resets_next_epoch_totals(trainer_config, monkeypatch):
    trainer = DayTrainer(trainer_config, 'cpu')
    def stop_monitor():
        raise TrainingBudgetExpired('fixture budget boundary before validation')
    monkeypatch.setattr(trainer, '_monitor', stop_monitor)
    result = trainer.train()
    assert result['status'] == 'time_limit' and result['bc_epochs_completed'] == 1
    resumed = DayTrainer(trainer_config, 'cpu', trainer_config.checkpoints_dir / 'latest.pt')
    assert resumed.bc_cursor.epoch == 1
    assert resumed.bc_epoch_examples == 0 and resumed.bc_epoch_loss == 0


def test_bc_warmstart_refuses_unverified_best_checkpoint(trainer_config):
    cfg = replace(trainer_config, improvement={**trainer_config.improvement, 'pretrain_epochs': 0})
    trainer = DayTrainer(cfg, 'cpu')
    trainer.budget.begin_session()
    try:
        trainer._initialize_teachers()
        trainer._monitor()
        path = cfg.checkpoints_dir / 'best_validation.pt'
        payload = torch.load(path, weights_only=False)
        payload['metadata']['day_version'] = 1
        torch.save(payload, path)
        with pytest.raises(ValueError, match='best'):
            trainer._imitation()
    finally:
        trainer.budget.close_session()
