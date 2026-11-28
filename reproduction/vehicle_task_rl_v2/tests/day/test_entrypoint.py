from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import Mock
from pathlib import Path
import subprocess
import sys

import pytest

from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.training.day_entrypoint import RunLock, process_alive, validate_run_paths


def test_uncertain_windows_process_blocks_restart(monkeypatch):
    import vehicle_task_rl.training.day_entrypoint as module
    kernel = SimpleNamespace(OpenProcess=Mock(return_value=0), GetExitCodeProcess=Mock(), CloseHandle=Mock())
    monkeypatch.setattr(module.os, 'name', 'nt')
    monkeypatch.setattr(module.ctypes, 'WinDLL', lambda *a, **kw: kernel, raising=False)
    monkeypatch.setattr(module.ctypes, 'get_last_error', lambda: 5, raising=False)
    with pytest.raises(OSError, match='cannot confirm'):
        process_alive(78792)


def test_live_stale_and_exclusive_lock(tmp_path, monkeypatch):
    import vehicle_task_rl.training.day_entrypoint as module
    path = tmp_path / 'run.lock'
    path.write_text(json.dumps({'pid': 123, 'owner': 'previous'}), encoding='utf-8')
    monkeypatch.setattr(module, 'process_alive', lambda pid: True)
    with pytest.raises(RuntimeError, match='active'):
        with RunLock(tmp_path):
            pass
    monkeypatch.setattr(module, 'process_alive', lambda pid: False)
    with pytest.raises(RuntimeError, match='resume'):
        with RunLock(tmp_path):
            pass
    with RunLock(tmp_path, resume=True):
        assert path.is_file()
        with pytest.raises(RuntimeError):
            with RunLock(tmp_path):
                pass
    assert not path.exists() and list(tmp_path.glob('run.lock.stale-*'))


def test_lock_never_removes_replaced_foreign_owner(tmp_path):
    with RunLock(tmp_path):
        (tmp_path / 'run.lock').write_text(json.dumps({'pid': 2, 'owner': 'someone-else'}), encoding='utf-8')
    assert (tmp_path / 'run.lock').is_file()


def test_legacy_outputs_and_checkpoint_refused(tmp_path):
    cfg = ExperimentConfig.for_test(tmp_path)
    with pytest.raises(ValueError, match='day-v2'):
        validate_run_paths(cfg, None)
    cfg = replace(cfg, processed_dir=tmp_path / 'data/synthetic/real_templates_day_v2',
                  results_dir=tmp_path / 'results/real_template_day_v2_20261005',
                  checkpoints_dir=tmp_path / 'checkpoints/real_template_day_v2_20261005')
    validate_run_paths(cfg, None)
    with pytest.raises(ValueError, match='resume'):
        validate_run_paths(cfg, tmp_path / 'old/latest.pt')


@pytest.mark.parametrize('script', ['train_day_v2.py', 'evaluate_day_v2.py', 'probe_day_training.py'])
def test_new_cli_help_without_launching_training(script):
    path = Path(__file__).resolve().parents[2] / 'scripts' / script
    result = subprocess.run([sys.executable, str(path), '--help'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '--config' in result.stdout and '--device' in result.stdout


def test_foreign_lock_replacement_during_stale_check_is_not_archived(tmp_path, monkeypatch):
    import vehicle_task_rl.training.day_entrypoint as module
    path = tmp_path / 'run.lock'
    path.write_text(json.dumps({'pid': 123, 'owner': 'old'}), encoding='utf-8')
    def race(pid):
        path.write_text(json.dumps({'pid': 456, 'owner': 'foreign'}), encoding='utf-8')
        return False
    monkeypatch.setattr(module, 'process_alive', race)
    with pytest.raises(RuntimeError, match='changed'):
        with RunLock(tmp_path, resume=True):
            pass
    assert json.loads(path.read_text(encoding='utf-8'))['owner'] == 'foreign'


def test_probe_choice_cannot_approve_unfrozen_reward_scale(tmp_path):
    from vehicle_task_rl.training.day_entrypoint import verify_probe_choice
    cfg = ExperimentConfig.for_test(tmp_path)
    path = tmp_path / 'diagnostics/day_v2_20261005/day_probe_choice.json'
    path.parent.mkdir(parents=True)
    safe = {'finite': True, 'max_logprob_difference': 0., 'error_type': None}
    path.write_text(json.dumps({'final_config_hash': cfg.normalized_hash, 'dataset_approval': {'seal': 'fixture'},
                               'selected_minibatch_size': 32, 'reward_scale_min': None,
                               'batches': {'16': safe, '32': safe}}), encoding='utf-8')
    with pytest.raises(ValueError, match='probe'):
        verify_probe_choice(cfg, {'seal': 'fixture'})
