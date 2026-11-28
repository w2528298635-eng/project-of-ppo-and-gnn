import importlib.util
from pathlib import Path
from unittest.mock import Mock
from types import SimpleNamespace
import pytest

@pytest.fixture
def entrypoint():
    path=Path(__file__).parents[2]/'scripts/train_synthetic.py'
    spec=importlib.util.spec_from_file_location('synthetic_entrypoint_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def test_windows_unknown_process_status_blocks_restart(entrypoint,monkeypatch):
    kernel=SimpleNamespace(OpenProcess=Mock(return_value=0),GetExitCodeProcess=Mock(),CloseHandle=Mock())
    monkeypatch.setattr(entrypoint.os,'name','nt')
    monkeypatch.setattr(entrypoint.ctypes,'windll',SimpleNamespace(kernel32=kernel),raising=False)
    monkeypatch.setattr(entrypoint.ctypes,'WinDLL',lambda *a,**kw:kernel,raising=False)
    monkeypatch.setattr(entrypoint.ctypes,'get_last_error',lambda:5,raising=False)
    with pytest.raises(OSError,match='cannot confirm'):
        entrypoint.process_alive(123)

def test_windows_nonexistent_process_is_safe_to_resume(entrypoint,monkeypatch):
    kernel=SimpleNamespace(OpenProcess=Mock(return_value=0),GetExitCodeProcess=Mock(),CloseHandle=Mock())
    monkeypatch.setattr(entrypoint.os,'name','nt')
    monkeypatch.setattr(entrypoint.ctypes,'windll',SimpleNamespace(kernel32=kernel),raising=False)
    monkeypatch.setattr(entrypoint.ctypes,'WinDLL',lambda *a,**kw:kernel,raising=False)
    monkeypatch.setattr(entrypoint.ctypes,'get_last_error',lambda:87,raising=False)
    assert entrypoint.process_alive(123) is False

def test_smoke_paths_preserve_previous_run_with_safe_tag(entrypoint,tmp_path):
    from dataclasses import replace
    from tests.training.test_improved import fixture_config
    cfg=replace(fixture_config(tmp_path),results_dir=tmp_path/'results/run',checkpoints_dir=tmp_path/'checkpoints/run')
    changed=entrypoint.smoke_config(cfg,'reviewfix')
    assert changed.results_dir==tmp_path/'results/run_smoke_reviewfix'
    assert changed.checkpoints_dir==tmp_path/'checkpoints/run_smoke_reviewfix'
    with pytest.raises(ValueError,match='tag'):
        entrypoint.smoke_config(cfg,'../escape')
