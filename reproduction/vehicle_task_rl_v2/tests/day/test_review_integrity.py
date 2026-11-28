"""Concrete final-review regressions; real small pipeline, not formal evidence."""
import json
import pickle
from dataclasses import replace

import pytest
import torch

from .pipeline_fixture import tiny_settings
from .test_difficulty import pilot_rows
from .test_trainer import trainer_config
from .test_evaluation import prepared
from vehicle_task_rl.synthetic.audit import write_json
from vehicle_task_rl.synthetic.day_generation import prepare_day_data
from vehicle_task_rl.synthetic.day_audit import audit_day_dataset, require_day_data_approval
from vehicle_task_rl.synthetic.sources import hash_inputs
from vehicle_task_rl.synthetic.templates import load_vehicles
from vehicle_task_rl.training.day_trainer import DayTrainer
from vehicle_task_rl.training.day_evaluation import evaluate_day_v2


@pytest.fixture
def audited_day(tmp_path):
    settings = tiny_settings(tmp_path)
    root = settings.output_root
    prepare_day_data(settings, phase='precheck')
    pre = json.loads((root / 'precheck.json').read_text(encoding='utf-8'))
    fleet = sorted(load_vehicles(settings.vehicles_csv), key=lambda v: v.vehicle_id)
    write_json(root / 'calibration.json', {'passed': True, 'source_hashes': pre['source_hashes'],
                                         'fleets': {'60': [v.vehicle_id for v in fleet]}})
    pilot_rows().to_csv(root / 'pilot_baselines.csv', index=False)
    prepare_day_data(settings, phase='generate')
    assert audit_day_dataset(root, settings).passed
    return settings


@pytest.mark.parametrize('name', ['normalization.json', 'template_splits.json', 'templates.jsonl'])
def test_audit_refuses_consumed_artifact_omitted_from_seal(audited_day, name):
    root = audited_day.output_root
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    del manifest['files'][name]
    write_json(root / 'manifest.json', manifest)
    assert not audit_day_dataset(root, audited_day).passed


def test_approval_refuses_extra_unlisted_instance(audited_day):
    root = audited_day.output_root
    source = next((root / 'instances/train').glob('*.pkl'))
    extra = replace(pickle.loads(source.read_bytes()), instance_id='unapproved-day')
    (source.parent / 'extra.pkl').write_bytes(pickle.dumps(extra, protocol=5))
    with pytest.raises(ValueError, match='instance|inventory'):
        require_day_data_approval(root, audited_day)


@pytest.mark.parametrize('change', ['frequency', 'precheck', 'split_order'])
def test_audit_rebinds_local_sampling_metadata_to_source(audited_day, change):
    root = audited_day.output_root
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    name = {'frequency': 'templates.jsonl', 'precheck': 'precheck.json',
            'split_order': 'template_splits.json'}[change]
    path = root / name
    if change == 'frequency':
        lines = [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
        lines[0]['frequency'] = 999999
        path.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in lines), encoding='utf-8')
    else:
        value = json.loads(path.read_text(encoding='utf-8'))
        if change == 'precheck':
            value['passed'] = False
        else:
            value['train'].reverse()
        write_json(path, value)
    manifest['files'][name] = hash_inputs({'x': path})['x']
    write_json(root / 'manifest.json', manifest)
    assert not audit_day_dataset(root, audited_day).passed


def test_complete_checkpoint_reconstructs_missing_summary_without_training(trainer_config, monkeypatch):
    import vehicle_task_rl.training.day_trainer as module
    trainer = DayTrainer(trainer_config, 'cpu')
    real = module._write
    def crash(path, data):
        if path.name == 'training_summary.json':
            raise OSError('simulated finalization crash')
        return real(path, data)
    monkeypatch.setattr(module, '_write', crash)
    with pytest.raises(OSError, match='finalization'):
        trainer.train()
    assert trainer.phase == 'complete'
    monkeypatch.setattr(module, '_write', real)
    resumed = DayTrainer(trainer_config, 'cpu', trainer_config.checkpoints_dir / 'latest.pt')
    before = [p.detach().clone() for p in resumed.model.parameters()]
    result = resumed.train()
    assert result['status'] == 'complete' and result['updates'] == 2
    assert result['bc_epochs_completed'] == 1
    for a, b in zip(before, resumed.model.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert resumed.train() == result


@pytest.mark.parametrize('field,value', [('task_count', 1), ('vehicle_count', 999)])
def test_evaluation_resume_checks_frozen_dimensions(trainer_config, field, value):
    trainer = prepared(trainer_config)
    frame = evaluate_day_v2(trainer, limit_seconds=60)
    frame[field] = value
    frame.to_csv(trainer.cfg.results_dir / 'final_comparison.csv', index=False)
    with pytest.raises(ValueError, match='dimension|count|invalid'):
        evaluate_day_v2(trainer, limit_seconds=60)


@pytest.mark.parametrize('change', ['late_vehicle', 'ranking'])
def test_teacher_restore_validates_complete_protected_schedule_before_state_load(trainer_config, monkeypatch, change):
    import vehicle_task_rl.training.day_trainer as module
    trainer = DayTrainer(trainer_config, 'cpu')
    trainer._initialize_teachers()
    trainer.budget.begin_session()
    trainer._save()
    trainer.budget.close_session()
    path = trainer.cfg.checkpoints_dir / 'latest.pt'
    payload = torch.load(path, weights_only=False)
    teacher = next(iter(payload['metadata']['teacher_pool'].values()))
    if change == 'late_vehicle':
        teacher['action_pairs'][-1][0] = 999
    else:
        teacher['total_tardiness'] += 100
    torch.save(payload, path)
    state_loads = []
    real = module.load_checkpoint
    def load(*args, **kwargs):
        state_loads.append(1)
        return real(*args, **kwargs)
    monkeypatch.setattr(module, 'load_checkpoint', load)
    with pytest.raises(ValueError, match='teacher|resume'):
        DayTrainer(trainer_config, 'cpu', path)
    assert not state_loads


def test_category_specification_results_are_committed_during_evaluation(trainer_config):
    trainer = prepared(trainer_config)
    frame = evaluate_day_v2(trainer, limit_seconds=60)
    assert 'category_specification_metrics' in frame
    for _, row in frame.iterrows():
        profile = json.loads(row.category_specification_metrics)
        assert sorted((r['category'], r['minimum_tonnage'], r['order_count']) for r in profile) == [
            ('叉车', 2.0, 2), ('叉车', 4.0, 1)]
        assert sum(r['total_tardiness'] for r in profile) == pytest.approx(row.total_tardiness)
        assert sum(r['on_time_count'] for r in profile) / 3 == pytest.approx(row.on_time_rate)
    path = trainer.cfg.results_dir / 'final_category_specification.csv'
    assert path.is_file()
