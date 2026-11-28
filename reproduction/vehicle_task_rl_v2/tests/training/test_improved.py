import json
import pickle
import random
from dataclasses import replace

import pytest
import torch
import pandas as pd

from tests.env.test_scheduling import make_instance
from vehicle_task_rl.config import ExperimentConfig, PPOConfig, RuntimeConfig, seed_everything
from vehicle_task_rl.training.improved import BalancedDaySampler, ImprovedTrainer


def test_balanced_day_sampler_covers_each_cycle_and_restores_next_choice():
    rng = random.Random(17)
    sampler = BalancedDaySampler(3, rng)
    assert set(sampler.next_index() for _ in range(3)) == {0, 1, 2}
    sampler.next_index()
    state = sampler.state_dict()
    expected = [sampler.next_index() for _ in range(8)]
    restored = BalancedDaySampler(3, random.Random(99), state)
    assert [restored.next_index() for _ in range(8)] == expected


def fixture_config(tmp_path):
    cfg = ExperimentConfig.for_test(tmp_path)
    for path in (cfg.node_json, cfg.paths_json, cfg.vehicle_parking_json):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{}', encoding='utf8')
    directory = cfg.processed_dir / 'instances' / 'train'
    directory.mkdir(parents=True)
    for index in range(2):
        with (directory / f'{index}.pkl').open('wb') as stream:
            pickle.dump(replace(make_instance(), instance_id=f'day-{index}'), stream)
    (cfg.processed_dir / 'normalization.json').write_text(json.dumps({
        'vehicle_categories': ['叉车'], 'task_types': ['厂内闪送'],
        'continuous_mean': {}, 'continuous_std': {},
    }), encoding='utf8')
    return replace(cfg, action_time_features=True,
                   ppo=PPOConfig(hidden_size=16, message_passing_layers=1,
                                 optimization_epochs=1, minibatch_size=2, target_kl=0.02),
                   runtime=RuntimeConfig(checkpoint_every_updates=1, max_stage_wall_hours=1,
                                         early_stop_patience_evaluations=10),
                   evaluation={'every_updates': 1}, improvement={
                       'pretrain_epochs': 1, 'pretrain_examples_per_day': 3,
                       'pretrain_evaluate_every': 1, 'total_updates': 2,
                       'episodes_per_update': 2, 'refresh_every_updates': 1,
                       'refresh_days': 1, 'refresh_samples': 2,
                       'refresh_imitation_epochs': 1, 'refresh_examples_per_day': 2,
                       'final_samples': 1, 'cpu_threads': 1,
                   })


def test_improved_pipeline_trains_saves_and_resumes_without_repeating_pretrain(tmp_path):
    cfg = fixture_config(tmp_path)
    seed_everything(13)
    trainer = ImprovedTrainer(cfg, 'cpu')
    result = trainer.train()
    assert result['updates'] == 2
    assert result['pretrain_epochs'] == 1
    assert len(trainer.teachers) == 2
    checkpoint = cfg.checkpoints_dir / 'latest.pt'
    payload = torch.load(checkpoint, weights_only=False)
    assert payload['metadata']['pretrain_epoch'] == 1
    assert len(payload['metadata']['teacher_pool']) == 2
    assert (cfg.results_dir / 'final_comparison.csv').exists()
    comparison = pd.read_csv(cfg.results_dir / 'final_comparison.csv')
    for _, day in comparison.groupby('instance_id'):
        times = day.set_index('policy')['inference_seconds']
        heuristic_time = sum(times[rule] for rule in ('ect', 'edd', 'min_slack'))
        assert times['best_heuristic'] >= heuristic_time - 1e-12
        assert times['hybrid'] >= times['best_heuristic'] + times['model_best_of_1'] - 1e-12
    resumed = ImprovedTrainer(cfg, 'cpu', checkpoint)
    assert resumed.day_sampler.state_dict() == trainer.day_sampler.state_dict()
    assert resumed.teachers == trainer.teachers
    resumed.train()
    records = [json.loads(line) for line in trainer.metrics_path.read_text().splitlines()]
    assert sum(row.get('event') == 'imitation_epoch' for row in records) == 1
    assert sum(row.get('event') == 'ppo_update' for row in records) == 2


def test_resume_rejects_changed_processed_due_dates(tmp_path):
    cfg = fixture_config(tmp_path)
    ImprovedTrainer(cfg, 'cpu').train()
    path = cfg.processed_dir / 'instances' / 'train' / '0.pkl'
    with path.open('rb') as stream:
        instance = pickle.load(stream)
    with path.open('wb') as stream:
        pickle.dump(replace(instance, tasks=(replace(instance.tasks[0], due_min=999), *instance.tasks[1:])), stream)
    with pytest.raises(ValueError, match='fingerprint'):
        ImprovedTrainer(cfg, 'cpu', cfg.checkpoints_dir / 'latest.pt')


def test_interruption_before_due_monitor_repeats_entire_uncheckpointed_update(tmp_path):
    cfg = fixture_config(tmp_path)
    cfg = replace(cfg, improvement={**cfg.improvement, 'pretrain_epochs': 0})
    trainer = ImprovedTrainer(cfg, 'cpu')
    original_monitor = trainer._monitor

    def interrupted_monitor():
        if trainer.global_update == 1:
            raise RuntimeError('simulated monitor interruption')
        return original_monitor()

    trainer._monitor = interrupted_monitor
    with pytest.raises(RuntimeError, match='simulated monitor interruption'):
        trainer.train()
    checkpoint = cfg.checkpoints_dir / 'latest.pt'
    payload = torch.load(checkpoint, weights_only=False)
    assert payload['metadata']['update'] == 0
    resumed = ImprovedTrainer(cfg, 'cpu', checkpoint)
    updates_monitored = []
    restored_monitor = resumed._monitor

    def recorded_monitor():
        updates_monitored.append(resumed.global_update)
        return restored_monitor()

    resumed._monitor = recorded_monitor
    resumed.train()
    assert 1 in updates_monitored
