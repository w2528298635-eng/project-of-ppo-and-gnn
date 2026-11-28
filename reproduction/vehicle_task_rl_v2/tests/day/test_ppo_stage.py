"""Catch unsafe BC->PPO transfer and budget-reset/repeated-BC regressions."""
from dataclasses import replace
import hashlib
import json

import pytest
import torch

from tests.day.test_trainer import trainer_config
from vehicle_task_rl.training.day_trainer import DayTrainer


@pytest.fixture
def parent(trainer_config):
    trainer = DayTrainer(trainer_config, 'cpu')
    trainer.budget.begin_session()
    trainer._initialize_teachers()
    trainer._imitation()
    trainer.budget.close_session()
    path = trainer.cfg.checkpoints_dir / 'best_validation.pt'
    return trainer_config, path, hashlib.sha256(path.read_bytes()).hexdigest()


def target_config(cfg):
    return replace(cfg, results_dir=cfg.results_dir.with_name('real_template_day_v2_ppo_20261006'),
                   checkpoints_dir=cfg.checkpoints_dir.with_name('real_template_day_v2_ppo_20261006'),
                   improvement={**cfg.improvement, 'pretrain_epochs': 0})


def test_transfer_runs_ppo_without_bc_or_changing_parent(parent):
    from experiments.day_v2_ppo import PPOStageTrainer
    cfg, path, digest = parent
    trainer = PPOStageTrainer(target_config(cfg), 'cpu')
    trainer.warmstart(cfg, path, digest)
    assert trainer.phase == 'ppo' and not trainer.optimizer.state
    assert trainer.bc_cursor.epoch == trainer.global_update == 0
    trainer.budget.begin_session()
    trainer._ppo_update()
    trainer.budget.close_session()
    assert trainer.global_update == 1
    records = [json.loads(x) for x in trainer.metrics_path.read_text().splitlines()]
    assert any(x['event'] == 'ppo_update' and x['optimized_transitions'] > 0 for x in records)
    assert not any(x['event'] in {'teacher_ready', 'imitation_epoch'} for x in records)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize('change', ['hash', 'config', 'code', 'data', 'normalization', 'weights'])
def test_transfer_rejects_untrusted_parent(parent, change):
    from experiments.day_v2_ppo import PPOStageTrainer
    cfg, path, digest = parent
    if change == 'hash':
        digest = '0' * 64
    else:
        payload = torch.load(path, weights_only=False)
        key = {'config': 'config_hash', 'code': 'code_hashes', 'data': 'dataset_approval',
               'normalization': 'normalization_hash'}.get(change)
        if key:
            payload['metadata'][key] = 'tampered'
        else:
            next(iter(payload['model_state'].values())).flatten()[0] = float('nan')
        torch.save(payload, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    trainer = PPOStageTrainer(target_config(cfg), 'cpu')
    with pytest.raises(ValueError):
        trainer.warmstart(cfg, path, digest)
    assert not (trainer.cfg.checkpoints_dir / 'latest.pt').exists()


def test_stage_resume_preserves_budget_and_parent_identity(parent):
    from experiments.day_v2_ppo import PPOStageTrainer
    cfg, path, digest = parent
    stage = PPOStageTrainer(target_config(cfg), 'cpu')
    stage.warmstart(cfg, path, digest)
    stage.budget.begin_session()
    stage._ppo_update()
    stage.budget.close_session()
    before = stage.budget.elapsed_seconds()
    resumed = PPOStageTrainer(stage.cfg, 'cpu', resume=stage.cfg.checkpoints_dir / 'latest.pt',
                              parent_cfg=cfg, parent_hash=digest)
    assert resumed.global_update == 1
    assert resumed.budget.elapsed_seconds() >= before
    assert resumed.parent_identity == stage.parent_identity
    payload = torch.load(stage.cfg.checkpoints_dir / 'latest.pt', weights_only=False)
    payload['metadata']['ppo_stage_entry_hash'] = 'tampered'
    torch.save(payload, stage.cfg.checkpoints_dir / 'latest.pt')
    with pytest.raises(ValueError):
        PPOStageTrainer(stage.cfg, 'cpu', resume=stage.cfg.checkpoints_dir / 'latest.pt',
                        parent_cfg=cfg, parent_hash=digest)


def test_transfer_rejects_changed_ppo_settings(parent):
    from experiments.day_v2_ppo import PPOStageTrainer
    cfg, path, digest = parent
    target = target_config(cfg)
    target = replace(target, ppo=replace(target.ppo, learning_rate=.2))
    with pytest.raises(ValueError):
        PPOStageTrainer(target, 'cpu').warmstart(cfg, path, digest)


def test_resume_rejects_matching_but_unapproved_manifest_parent(parent):
    from experiments.day_v2_ppo import PPOStageTrainer
    cfg, path, digest = parent
    stage = PPOStageTrainer(target_config(cfg), 'cpu')
    stage.warmstart(cfg, path, digest)
    stage.budget.begin_session()
    stage._save()
    stage.budget.close_session()
    checkpoint = stage.cfg.checkpoints_dir / 'latest.pt'
    payload = torch.load(checkpoint, weights_only=False)
    payload['metadata']['ppo_stage_parent']['config_hash'] = 'forged-parent'
    torch.save(payload, checkpoint)
    manifest_path = stage.cfg.results_dir / 'stage_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['parent']['config_hash'] = 'forged-parent'
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        PPOStageTrainer(stage.cfg, 'cpu', resume=checkpoint, parent_cfg=cfg, parent_hash=digest)


def test_fresh_stage_recheck_rejects_state_appearing_after_preflight(parent):
    from experiments.day_v2_ppo import check_fresh_stage
    cfg, _, _ = parent
    target = target_config(cfg)
    check_fresh_stage(target)
    target.results_dir.mkdir(parents=True)
    (target.results_dir / 'training_budget.json').write_text('{}')
    with pytest.raises(ValueError):
        check_fresh_stage(target)


def test_resume_cannot_recreate_lost_budget(parent):
    from experiments.day_v2_ppo import PPOStageTrainer, prepare_stage_budget
    cfg, path, digest = parent
    stage = PPOStageTrainer(target_config(cfg), 'cpu')
    stage.warmstart(cfg, path, digest)
    stage.budget.begin_session()
    stage._save()
    stage.budget.close_session()
    stage.budget.path.unlink()
    with pytest.raises(ValueError):
        prepare_stage_budget(stage.cfg, resume=True, evaluate_only=False)
    assert not stage.budget.path.exists()


def test_complete_parent_requires_actual_all_days_not_summary_claim():
    from experiments.day_v2_ppo import require_complete_coverage
    import pandas as pd
    from types import SimpleNamespace
    complete_day = pd.DataFrame({'instance_id': ['day-a'] * 7})
    expected = [SimpleNamespace(instance_id='day-a'), SimpleNamespace(instance_id='day-b')]
    with pytest.raises(ValueError):
        require_complete_coverage(complete_day, expected)


def test_resume_checks_budget_floor_before_startup_can_hide_rollback(parent):
    from experiments.day_v2_ppo import PPOStageTrainer, prepare_stage_budget
    cfg, path, digest = parent
    stage = PPOStageTrainer(target_config(cfg), 'cpu')
    stage.warmstart(cfg, path, digest)
    stage.budget.begin_session()
    stage._save()
    stage.budget.close_session()
    checkpoint = stage.cfg.checkpoints_dir / 'latest.pt'
    payload = torch.load(checkpoint, weights_only=False)
    payload['metadata']['budget_elapsed_seconds'] = 10.
    torch.save(payload, checkpoint)
    state = json.loads(stage.budget.path.read_text())
    state['elapsed_seconds'] = 9.
    stage.budget.path.write_text(json.dumps(state))
    before = stage.budget.path.read_bytes()
    with pytest.raises(ValueError):
        prepare_stage_budget(stage.cfg, resume=True, evaluate_only=False)
    assert stage.budget.path.read_bytes() == before


def test_resume_accepts_prestartup_accounting_covering_checkpoint(parent):
    from experiments.day_v2_ppo import PPOStageTrainer, prepare_stage_budget
    cfg, path, digest = parent
    stage = PPOStageTrainer(target_config(cfg), 'cpu')
    stage.warmstart(cfg, path, digest)
    stage.budget.begin_session()
    stage._save()
    stage.budget.close_session()
    checkpoint = stage.cfg.checkpoints_dir / 'latest.pt'
    payload = torch.load(checkpoint, weights_only=False)
    payload['metadata']['budget_elapsed_seconds'] = 9.
    torch.save(payload, checkpoint)
    state = json.loads(stage.budget.path.read_text())
    state['elapsed_seconds'] = 10.
    stage.budget.path.write_text(json.dumps(state))
    resumed = prepare_stage_budget(stage.cfg, resume=True, evaluate_only=False)
    assert resumed.elapsed_seconds() >= 10.
    assert resumed.state['sessions'] == 2
