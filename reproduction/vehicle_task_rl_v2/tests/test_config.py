from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from vehicle_task_rl.config import ExperimentConfig, seed_everything


def test_config_resolves_all_outputs_inside_new_project(tmp_path: Path) -> None:
    cfg = ExperimentConfig.for_test(tmp_path)

    assert cfg.processed_dir.is_relative_to(tmp_path)
    assert cfg.results_dir.is_relative_to(tmp_path)
    assert cfg.checkpoints_dir.is_relative_to(tmp_path)


def test_seed_everything_repeats_numpy_and_torch() -> None:
    seed_everything(17)
    first = (np.random.random(), torch.rand(1).item())
    seed_everything(17)
    second = (np.random.random(), torch.rand(1).item())

    assert first == second
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


def test_load_resolves_environment_override_and_explicit_road_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "experiment"
    monkeypatch.setenv("VEHICLE_TASK_RL_ROOT", str(project))
    config_path = Path(__file__).parents[1] / "configs" / "base.yaml"

    cfg = ExperimentConfig.load(config_path)

    assert cfg.project_root == project.resolve()
    assert cfg.node_json.name == "location-1(3).json"
    assert cfg.paths_json.name == "factory_paths.json"
    assert len(cfg.excel_files) == 6
    assert cfg.normalized_hash == cfg.normalized_hash


def test_load_rejects_output_path_outside_project(tmp_path: Path) -> None:
    config = tmp_path / "unsafe.yaml"
    config.write_text(
        "paths:\n"
        f"  project_root: '{tmp_path.as_posix()}'\n"
        "  processed_dir: 'C:/outside/processed'\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="inside project_root"):
        ExperimentConfig.load(config)
