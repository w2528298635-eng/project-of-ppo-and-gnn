from dataclasses import replace
from pathlib import Path
import pickle

import pytest
from vehicle_task_rl.domain import Vehicle

from vehicle_task_rl.synthetic.day_generation import generate_candidate, fit_day_normalization, prepare_day_data
from vehicle_task_rl.synthetic.day_settings import DayDataSettings
from .test_split import balanced_library
from .test_capacity import fleet_day
from .pipeline_fixture import tiny_settings
from .test_difficulty import pilot_rows
from vehicle_task_rl.synthetic.audit import write_json
from vehicle_task_rl.synthetic.day_audit import audit_day_dataset, require_day_data_approval
from vehicle_task_rl.synthetic.templates import load_vehicles
import json


def test_training_only_normalization_and_fixed_holdout_fleet():
    train = fleet_day(60, 0)
    other = replace(train, vehicles=tuple(replace(v, tonnage=1000) for v in train.vehicles))
    result = fit_day_normalization([train], balanced_library())
    assert result['continuous_mean']['vehicle_tonnage'] == 1
    assert fit_day_normalization([other], balanced_library())['continuous_mean']['vehicle_tonnage'] == 1000


def test_legal_zero_tardiness_candidate_not_filtered_by_performance(tmp_path):
    settings = tiny_settings(tmp_path)
    vehicles = tuple(Vehicle(f'{c}-{i}', c, 10, 'p') for c in ('叉车', '货车', '牵引车') for i in range(20))

    class Table:
        def time(self, a, b):
            return 0.

    day, metadata, reasons = generate_candidate(balanced_library(), {'叉车': 1/3, '货车': 1/3, '牵引车': 1/3},
                                               vehicles, Table(), settings, instance_id='train-fixture', split='train',
                                               task_count=60, sampling_seed=1)
    assert not reasons
    assert day.vehicles == vehicles
    assert metadata['template_ids'] and metadata['certificate']['vehicle_orders']
    assert pickle.dumps(day, protocol=5) == pickle.dumps(generate_candidate(
        balanced_library(), {'叉车': 1/3, '货车': 1/3, '牵引车': 1/3}, vehicles, Table(), settings,
        instance_id='train-fixture', split='train', task_count=60, sampling_seed=1)[0], protocol=5)


def test_generate_refuses_missing_calibration_or_existing_manifest(tmp_path):
    settings = tiny_settings(tmp_path)
    settings = replace(settings, output_root=tmp_path)
    with pytest.raises(ValueError, match='calibrat'):
        prepare_day_data(settings, phase='generate')
    (tmp_path / 'manifest.json').write_text('{}')
    with pytest.raises(FileExistsError, match='frozen'):
        prepare_day_data(settings, phase='generate')


def test_tiny_pipeline_seal_and_tamper_detection(tmp_path):
    settings = tiny_settings(tmp_path)
    root = settings.output_root
    prepare_day_data(settings, phase='precheck')
    pre = json.loads((root / 'precheck.json').read_text(encoding='utf-8'))
    assert pre['passed']
    assert pre['source_hashes']['day_settings'] != pre['source_hashes']['template_settings']
    # A controlled gate fixture isolates generation/audit from performance calibration.
    write_json(root / 'calibration.json', {'passed': True, 'source_hashes': pre['source_hashes'],
        'fleets': {'60': [v.vehicle_id for v in sorted(load_vehicles(settings.vehicles_csv), key=lambda v: v.vehicle_id)]}})
    pilot_rows().to_csv(root / 'pilot_baselines.csv', index=False)
    prepare_day_data(settings, phase='generate')
    report = audit_day_dataset(root, settings)
    assert report.passed, report.issues
    assert report.summary['instances'] == 3 and report.summary['orders'] == 180
    profiles = report.summary['category_specification_counts']
    assert sum(sum(counts.values()) for counts in profiles.values()) == 180
    assert profiles['叉车']['1.0'] == 60
    assert sum(report.summary['due_bin_counts']) == 180
    assert report.summary['formal_candidate_count'] == 3
    assert report.summary['candidate_retained_service_verified'] is True
    assert len(report.summary['per_instance_load_and_competition']) == 3
    approval = require_day_data_approval(root, settings)
    assert approval['dataset_seal'] == report.fingerprint
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    metadata_path = root / manifest['records'][0]['metadata_path']
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    metadata['certificate']['vehicle_orders'][0].append(0)
    write_json(metadata_path, metadata)
    assert not audit_day_dataset(root, settings).passed
    with pytest.raises(ValueError, match='approval'):
        require_day_data_approval(root, settings)


def test_precheck_rejects_changed_verified_sources(tmp_path):
    settings = tiny_settings(tmp_path)
    settings.source_paths[0].write_bytes(b'changed')
    with pytest.raises(ValueError, match='sources changed'):
        prepare_day_data(settings, phase='precheck')
    assert not (settings.output_root / 'manifest.json').exists()
    assert list(settings.output_root.glob('precheck_error_*.json'))


def test_calibration_failure_preserves_budget_and_forbids_generation(tmp_path):
    settings = tiny_settings(tmp_path)
    prepare_day_data(settings, phase='precheck')
    with pytest.raises(ValueError, match='calibration difficulty'):
        prepare_day_data(settings, phase='calibrate')
    root = settings.output_root
    state = json.loads((root / 'calibration.json').read_text(encoding='utf-8'))
    budget = json.loads((root / 'pilot_budget.json').read_text(encoding='utf-8'))
    assert not state['passed'] and budget['elapsed_seconds'] > 0 and budget['session_start_utc'] is None
    with pytest.raises(ValueError, match='not approved'):
        prepare_day_data(settings, phase='generate')


def test_explicit_failed_precheck_retry_archives_original_bytes(tmp_path):
    settings = tiny_settings(tmp_path)
    root = settings.output_root
    prepare_day_data(settings, phase='precheck')
    state = json.loads((root / 'precheck.json').read_text(encoding='utf-8'))
    state['passed'] = False  # boundary fixture: a failed previous gate, not new approval
    write_json(root / 'precheck.json', state)
    write_json(root / 'precheck_error_001.json', {'error': 'prior distribution failure'})
    originals = {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}
    with pytest.raises(FileExistsError):
        prepare_day_data(settings, phase='precheck')
    prepare_day_data(settings, phase='precheck', retry_precheck=True)
    archived = root / 'precheck_history' / 'attempt-001'
    assert all((archived / name).read_bytes() == value for name, value in originals.items())
    assert json.loads((root / 'precheck.json').read_text(encoding='utf-8'))['passed']
    assert json.loads((archived / 'precheck.json').read_text(encoding='utf-8'))['passed'] is False
    assert not (root / 'manifest.json').exists()
    assert not (root / 'pilot_budget.json').exists()


@pytest.mark.parametrize('block', ['passed', 'calibrated', 'changed_source'])
def test_precheck_retry_refuses_approved_or_changed_inputs(tmp_path, block):
    settings = tiny_settings(tmp_path)
    root = settings.output_root
    prepare_day_data(settings, phase='precheck')
    path = root / 'precheck.json'
    state = json.loads(path.read_text(encoding='utf-8'))
    if block != 'passed':
        state['passed'] = False
        write_json(path, state)
    before = path.read_bytes()
    if block == 'calibrated':
        write_json(root / 'calibration.json', {'passed': False})
    if block == 'changed_source':
        settings.source_paths[0].write_bytes(b'changed')
    with pytest.raises(ValueError, match='retry'):
        prepare_day_data(settings, phase='precheck', retry_precheck=True)
    assert path.read_bytes() == before
    assert not (root / 'precheck_history').exists()


def test_formal_attempt_limit_keeps_every_incompatible_candidate(tmp_path):
    # Removing the 3*target bound or discarding rejected evidence breaks this test.
    settings = tiny_settings(tmp_path)
    root = settings.output_root
    prepare_day_data(settings, phase='precheck')
    pre = json.loads((root / 'precheck.json').read_text(encoding='utf-8'))
    fork = next(v for v in load_vehicles(settings.vehicles_csv) if v.category == '叉车')
    write_json(root / 'calibration.json', {'passed': True, 'source_hashes': pre['source_hashes'],
                                         'fleets': {'60': [fork.vehicle_id]}})
    with pytest.raises(ValueError, match='attempts exhausted'):
        prepare_day_data(settings, phase='generate')
    ledger = json.loads((root / 'formal_candidates.json').read_text(encoding='utf-8'))
    assert len(ledger) == 3
    assert all(row['reasons'] == ['no_compatible_vehicle'] for row in ledger)
    assert len(list((root / 'candidates' / 'formal').glob('*.pkl'))) == 3
    assert len(list((root / 'candidates' / 'formal').glob('*.json'))) == 3
    assert not (root / 'manifest.json').exists()


@pytest.mark.parametrize('tamper', ['missing_instance', 'duplicate_id', 'escaping_metadata',
                                  'route_cache', 'code_fingerprint', 'normalization', 'forged_service_counts'])
def test_independent_audit_rejects_broken_or_changed_artifacts(tmp_path, tamper):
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
    mp = root / 'manifest.json'
    manifest = json.loads(mp.read_text(encoding='utf-8'))
    record = manifest['records'][0]
    if tamper == 'missing_instance':
        (root / record['instance_path']).unlink()
    elif tamper == 'duplicate_id':
        manifest['records'][1]['instance_id'] = record['instance_id']
    elif tamper == 'escaping_metadata':
        record['metadata_path'] = '../outside.json'
    elif tamper == 'route_cache':
        path = root / record['cache_path']
        path.write_bytes(path.read_bytes() + b'altered')
    elif tamper == 'code_fingerprint':
        key = next(iter(manifest['code_hashes']))
        manifest['code_hashes'][key] = '0' * 64
    elif tamper == 'forged_service_counts':
        from vehicle_task_rl.synthetic.sources import hash_inputs
        path = root / 'service_distributions.json'
        values = json.loads(path.read_text(encoding='utf-8'))
        key = next(iter(values['candidate']['load']['叉车']))
        values['candidate']['load']['叉车'][key] += 1
        write_json(path, values)
        # Even a matching file hash cannot replace independent recomputation.
        manifest['files']['service_distributions.json'] = hash_inputs({'x': path})['x']
    else:
        path = root / 'normalization.json'
        values = json.loads(path.read_text(encoding='utf-8'))
        values['continuous_mean']['vehicle_tonnage'] = 1000.
        write_json(path, values)
    write_json(mp, manifest)
    report = audit_day_dataset(root, settings)
    assert not report.passed, tamper
    with pytest.raises(ValueError, match='approval'):
        require_day_data_approval(root, settings)
