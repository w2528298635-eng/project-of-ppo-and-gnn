"""Legacy model audit checks may not invalidate new versioned source files."""

import hashlib

import pytest

from vehicle_task_rl.rebuild.legacy_audit import verify_historical_sources


def test_historical_source_check_ignores_new_files_but_checks_every_sealed_file(tmp_path):
    old = tmp_path / "vehicle_task_rl" / "old.py"
    old.parent.mkdir()
    old.write_bytes(b"historical code")
    expected = {"vehicle_task_rl/old.py": hashlib.sha256(old.read_bytes()).hexdigest()}
    assert verify_historical_sources(tmp_path, expected) == 1
    (old.parent / "new.py").write_bytes(b"new analysis")
    assert verify_historical_sources(tmp_path, expected) == 1
    old.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="historical source"):
        verify_historical_sources(tmp_path, expected)


def test_historical_source_check_rejects_empty_or_missing_manifest(tmp_path):
    with pytest.raises(ValueError, match="historical source"):
        verify_historical_sources(tmp_path, {})
    with pytest.raises(ValueError, match="historical source"):
        verify_historical_sources(tmp_path, {"missing.py": "0" * 64})
