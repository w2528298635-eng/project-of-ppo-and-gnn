"""New data may consume only source bytes sealed by the old TRAIN manifest."""

import hashlib

import pytest

from vehicle_task_rl.rebuild.v3_source import sealed_path


def test_sealed_path_rejects_changed_or_unlisted_bytes(tmp_path):
    source = tmp_path / "train.metadata.json"
    source.write_bytes(b"approved")
    manifest = {"files": {source.name: hashlib.sha256(source.read_bytes()).hexdigest()}}
    assert sealed_path(tmp_path, manifest, source.name) == source.resolve()
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="sealed TRAIN"):
        sealed_path(tmp_path, manifest, source.name)
    with pytest.raises(ValueError, match="sealed TRAIN"):
        sealed_path(tmp_path, manifest, "missing.json")


def test_sealed_path_rejects_path_escape(tmp_path):
    with pytest.raises(ValueError, match="sealed TRAIN"):
        sealed_path(tmp_path, {"files": {"../outside": "0" * 64}}, "../outside")
