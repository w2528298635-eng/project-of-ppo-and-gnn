import json
from pathlib import Path

import pytest
import torch

from experiments import ppo_v32_counterfactual_20261122 as frozen
from experiments import ppo_v32_counterfactual_durable_20261123 as durable


def test_screen_reuse_rejects_changed_source_or_normalization(tmp_path):
    directory = tmp_path / "ppo_v32_counterfactual_20261122_001"
    directory.mkdir()
    screen_path = directory / "screen_result.json"
    screen_path.write_text(json.dumps({
        "status": "pass", "screen_updates": 20,
        "test_read": False, "confirmation_read": False,
    }), encoding="utf-8")
    protocol_path = directory / "protocol.json"
    protocol_path.write_text(json.dumps({
        "config": frozen.CONFIG,
        "dataset_manifest_sha256": "manifest",
        "normalization_sha256": "other-normalization",
        "source_sha256": {"src/vehicle_task_rl/rebuild/v3_model.py": "wrong"},
    }), encoding="utf-8")
    identity = {"manifest_sha": "manifest", "normalization_sha": "norm",
                "source_files_sha256": {name: "right" for name in frozen.SOURCE_FILES}}

    with pytest.raises(ValueError, match="screen gate or protocol differs"):
        durable._screen_gate(screen_path, identity)


def test_model_digest_changes_when_a_weight_changes():
    first = {"a": torch.tensor([1.0, 2.0])}
    second = {"a": torch.tensor([1.0, 3.0])}
    assert durable._state_digest(first) != durable._state_digest(second)


def test_watchdog_does_not_stop_after_preprotocol_launch_failures():
    watcher = (Path(__file__).resolve().parents[2] / "experiments" /
               "watch_v32_durable_20261123.ps1").read_text(encoding="utf-8")
    assert "six pre-protocol failures" not in watcher
    assert "fixed deadline exceeded" in watcher
