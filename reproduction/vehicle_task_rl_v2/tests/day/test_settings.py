import hashlib
from pathlib import Path

import pytest
import yaml

from vehicle_task_rl.synthetic.day_settings import DayDataSettings

PROJECT = Path(__file__).resolve().parents[2]
CONFIG = PROJECT / 'configs/synthetic_day_v2.yaml'


def altered_config(tmp_path, **changes):
    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    cfg.update(changes)
    target = tmp_path / 'day.yaml'
    target.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding='utf-8')
    return target


def test_day_contract_exact_values():
    settings = DayDataSettings.load(CONFIG)
    assert settings.day_horizon_min == 720
    assert settings.ect_limit_min == 540
    assert settings.task_counts == (60, 80, 100)
    assert settings.fleet_sizes == (16, 20, 24, 28, 32)
    assert settings.handling_ranges == {'叉车': (10, 25), '货车': (15, 35), '牵引车': (20, 45)}
    assert settings.train_counts == (100, 100, 100)
    assert settings.holdout_per_scale == 15
    assert settings.pilot_limit_seconds == 1800
    assert (settings.due_start_min, settings.due_end_min, settings.bin_count) == (60, 720, 12)
    assert settings.batch_fraction == .5
    assert settings.batch_size_range == (3, 6)
    assert all(path.is_file() for path in settings.input_paths().values())
    assert settings.input_paths()['day_settings'] == CONFIG
    assert settings.input_paths()['template_settings'] != CONFIG


@pytest.mark.parametrize('output', ['data/synthetic/real_templates_v1', '../outside', 'D:/unsafe'])
def test_refuses_legacy_or_outside_output(tmp_path, output):
    with pytest.raises(ValueError, match='output'):
        DayDataSettings.load(altered_config(tmp_path, output=output))


def test_settings_round_trip_hash_changes(tmp_path):
    original = DayDataSettings.load(CONFIG)
    changed_path = altered_config(tmp_path, seed=20261006)
    changed = DayDataSettings.load(changed_path)
    assert original.settings_hash != changed.settings_hash
    assert changed.settings_hash == hashlib.sha256(changed_path.read_bytes()).hexdigest()


def test_missing_inputs_fail_closed(tmp_path):
    with pytest.raises(FileNotFoundError, match='missing'):
        DayDataSettings.load(altered_config(tmp_path, node_json=str(tmp_path / 'missing.json')))
