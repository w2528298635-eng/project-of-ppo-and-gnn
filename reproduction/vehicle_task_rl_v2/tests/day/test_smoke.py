from dataclasses import replace
import json
import pickle

from .pipeline_fixture import tiny_settings
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.baselines import ect_reference
from vehicle_task_rl.synthetic.audit import write_json
from vehicle_task_rl.synthetic.day_generation import prepare_day_data
from vehicle_task_rl.synthetic.templates import load_vehicles
from vehicle_task_rl.training.day_smoke import build_smoke_instances, smoke_config


def test_smoke_inputs_are_independent_and_byte_identical(tmp_path):
    settings = tiny_settings(tmp_path)
    prepare_day_data(settings, phase='precheck')
    root = settings.output_root
    pre = json.loads((root / 'precheck.json').read_text(encoding='utf-8'))
    write_json(root / 'calibration.json', {'passed': True, 'source_hashes': pre['source_hashes'],
        'fleets': {'60': [v.vehicle_id for v in sorted(load_vehicles(settings.vehicles_csv), key=lambda v: v.vehicle_id)]}})
    cfg = replace(ExperimentConfig.for_test(tmp_path), processed_dir=root, seed=20261005)
    before = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
    one = build_smoke_instances(cfg, settings, 'train')
    two = build_smoke_instances(cfg, settings, 'train')
    assert [i.n_tasks for i in one] == [8, 12, 16, 20]
    assert all(i.instance_id.startswith('smoke-train') and ect_reference(i).makespan <= 540 for i in one)
    assert [pickle.dumps(i, protocol=5) for i in one] == [pickle.dumps(i, protocol=5) for i in two]
    assert len(build_smoke_instances(cfg, settings, 'validation')) == len(build_smoke_instances(cfg, settings, 'test')) == 2
    assert {p: p.read_bytes() for p in root.rglob('*') if p.is_file()} == before
    changed = smoke_config(cfg, 'preflight')
    assert changed.runtime.max_stage_wall_hours == .25
    assert changed.improvement['pretrain_epochs'] == changed.improvement['total_updates'] == 2
