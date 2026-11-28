"""The frozen BC4 may be read from stored seals, never re-approved from absent raw inputs."""

from dataclasses import replace
import importlib
import importlib.util
import json
from pathlib import Path
import shutil

import pytest
import torch

from vehicle_task_rl.config import ExperimentConfig


ROOT = Path(__file__).resolve().parents[2]
MODULE = "experiments.ppo_first_multi_alt_offline_loader_20261017"
PARENT_SHA = "4f97e83239c3b13a4075bfa3c6c9b6e92fff3e97029ada83d998ad27757efeb3"


def _loader():
    assert importlib.util.find_spec(MODULE) is not None, "Offline loader is not implemented"
    return importlib.import_module(MODULE)


def _real():
    config = ExperimentConfig.load(ROOT / "configs/train_day_v2.yaml")
    return config, config.checkpoints_dir / "best_validation.pt"


def test_real_frozen_bc4_loads_without_missing_desktop_sources():
    loader = _loader()
    config, parent = _real()
    model, schema, approval = loader.load_sealed_bc4(config, parent, PARENT_SHA, "cpu")
    assert len(model.state_dict()) == 66
    assert all(torch.isfinite(t).all() for t in model.state_dict().values())
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    assert approval["dataset_seal"] == "6377c2ff29642e5f639e49247101a7a0caa6884314de0857231aae3a58471567"
    assert schema is not None
    assert loader.sha(parent) == PARENT_SHA


def test_offline_stored_seal_rejects_audit_manifest_and_settings_tamper(tmp_path):
    loader = _loader()
    config, parent = _real()
    payload = torch.load(parent, map_location="cpu", weights_only=False)
    expected = payload["metadata"]["dataset_approval"]
    day_config = Path(config.improvement["day_data_config"])
    for name in ("audit_after.json", "manifest.json"):
        shutil.copy2(config.processed_dir / name, tmp_path / name)
    copied_settings = tmp_path / "day_settings.yaml"
    shutil.copy2(day_config, copied_settings)
    assert loader.verify_stored_approval(tmp_path, copied_settings, expected) == expected
    for name in ("audit_after.json", "manifest.json", "day_settings.yaml"):
        path = tmp_path / name
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"\n# changed\n")
            with pytest.raises(ValueError, match="approval|seal|hash"):
                loader.verify_stored_approval(tmp_path, copied_settings, expected)
        finally:
            path.write_bytes(original)
    report_path = tmp_path / "audit_after.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["passed"] = False
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="approval|seal|hash"):
        loader.verify_stored_approval(tmp_path, copied_settings, expected)


def test_offline_loader_refuses_wrong_parent_and_train_hash_failure(monkeypatch):
    loader = _loader()
    config, parent = _real()
    with pytest.raises(ValueError, match="Parent hash"):
        loader.load_sealed_bc4(config, parent, "0" * 64, "cpu")
    # The real TRAIN loader independently checks the manifest hash of every instance.
    def changed_train_bytes(*_args):
        raise ValueError("day instance bytes differ from sealed record")
    monkeypatch.setattr(loader, "load_day_instances", changed_train_bytes)
    with pytest.raises(ValueError, match="day instance bytes"):
        loader.load_sealed_bc4(config, parent, PARENT_SHA, "cpu")


def test_offline_loader_rejects_changed_normalization(monkeypatch):
    loader = _loader()
    config, parent = _real()
    original = loader.load_feature_schema
    def changed_normalization(path):
        schema, stats, _digest = original(path)
        return schema, stats, "0" * 64
    monkeypatch.setattr(loader, "load_feature_schema", changed_normalization)
    with pytest.raises(ValueError, match="metadata|normalization"):
        loader.load_sealed_bc4(config, parent, PARENT_SHA, "cpu")
