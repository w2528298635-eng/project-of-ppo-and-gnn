"""Typed experiment configuration and reproducibility helpers."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import yaml


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_environment(value: str) -> str:
    """Expand ``${NAME}`` and ``${NAME:-default}`` without shell evaluation."""

    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        if name in os.environ:
            return os.environ[name]
        if default is not None:
            return default
        raise ValueError(f"Environment variable {name!r} is required")

    return _ENV_PATTERN.sub(replace, value)


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml(path: Path, seen: frozenset[Path] = frozenset()) -> dict[str, Any]:
    path = path.expanduser().resolve()
    if path in seen:
        raise ValueError(f"Circular configuration inheritance involving {path}")
    with path.open("r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    parent = loaded.pop("extends", None)
    if parent is None:
        return loaded
    parent_path = (path.parent / _expand_environment(str(parent))).resolve()
    return _deep_merge(_load_yaml(parent_path, seen | {path}), loaded)


def _path(value: object, *, base: Path | None = None) -> Path:
    resolved = Path(_expand_environment(str(value))).expanduser()
    if not resolved.is_absolute() and base is not None:
        resolved = base / resolved
    return resolved.resolve()


def _inside(path: Path, root: Path, label: str) -> Path:
    if not path.is_relative_to(root):
        raise ValueError(f"{label} must be inside project_root: {path}")
    return path


@dataclass(frozen=True, slots=True)
class PPOConfig:
    hidden_size: int = 128
    message_passing_layers: int = 2
    learning_rate: float = 3e-4
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    max_grad_norm: float = 0.5
    optimization_epochs: int = 4
    minibatch_size: int = 32
    value_loss: str = "mse"
    target_kl: float | None = None


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    checkpoint_every_updates: int = 25
    max_stage_wall_hours: float = 12.0
    early_stop_patience_evaluations: int = 8


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    project_root: Path
    legacy_root: Path
    raw_data_root: Path
    node_json: Path
    paths_json: Path
    vehicle_parking_json: Path
    excel_files: Mapping[str, Path] = field(default_factory=dict)
    processed_dir: Path = Path("data/processed")
    results_dir: Path = Path("results")
    checkpoints_dir: Path = Path("checkpoints")
    seed: int = 20260920
    speed_kmh: float = 8.0
    vehicle_count: int = 58
    top_k: int = 5
    action_time_features: bool = False
    balance_lambda: float = 0.05
    snap_bbox_margin_m: float = 2000.0
    coordinate_cleaning_version: str = "bbox2000_train_q3_3iqr_v1"
    validation_dates: tuple[str, ...] = ()
    test_dates: tuple[str, ...] = ()
    ppo: PPOConfig = field(default_factory=PPOConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    curriculum: tuple[Mapping[str, Any], ...] = ()
    evaluation: Mapping[str, Any] = field(default_factory=dict)
    improvement: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "ExperimentConfig":
        data = _load_yaml(Path(path))
        paths = data.get("paths", {})
        if not isinstance(paths, Mapping):
            raise ValueError("paths must be a mapping")

        project_root = _path(paths.get("project_root", Path(path).resolve().parent.parent))
        legacy_root = _path(paths.get("legacy_root", project_root))
        raw_root = _path(paths.get("raw_data_root", project_root / "data" / "raw"))
        node_json = _path(paths.get("node_json", legacy_root / "location-1(3).json"))
        paths_json = _path(paths.get("paths_json", legacy_root / "factory_paths.json"))
        parking_json = _path(
            paths.get("vehicle_parking_json", legacy_root / "vehicle_parking.json")
        )

        excel_values = paths.get("excel_files", {})
        if not isinstance(excel_values, Mapping):
            raise ValueError("paths.excel_files must be a mapping")
        excel_files = {
            str(name): _path(value, base=raw_root) for name, value in excel_values.items()
        }

        processed = _inside(
            _path(paths.get("processed_dir", "data/processed"), base=project_root),
            project_root,
            "processed_dir",
        )
        results = _inside(
            _path(paths.get("results_dir", "results"), base=project_root),
            project_root,
            "results_dir",
        )
        checkpoints = _inside(
            _path(paths.get("checkpoints_dir", "checkpoints"), base=project_root),
            project_root,
            "checkpoints_dir",
        )

        experiment = data.get("experiment", {})
        splits = data.get("splits", {})
        return cls(
            project_root=project_root,
            legacy_root=legacy_root,
            raw_data_root=raw_root,
            node_json=node_json,
            paths_json=paths_json,
            vehicle_parking_json=parking_json,
            excel_files=excel_files,
            processed_dir=processed,
            results_dir=results,
            checkpoints_dir=checkpoints,
            seed=int(experiment.get("seed", 20260920)),
            speed_kmh=float(experiment.get("speed_kmh", 8.0)),
            vehicle_count=int(experiment.get("vehicle_count", 58)),
            top_k=int(experiment.get("top_k", 5)),
            action_time_features=bool(experiment.get("action_time_features", False)),
            balance_lambda=float(experiment.get("balance_lambda", 0.05)),
            snap_bbox_margin_m=float(experiment.get("snap_bbox_margin_m", 2000.0)),
            coordinate_cleaning_version=str(
                experiment.get("coordinate_cleaning_version", "bbox2000_train_q3_3iqr_v1")
            ),
            validation_dates=tuple(str(x) for x in splits.get("validation_dates", ())),
            test_dates=tuple(str(x) for x in splits.get("test_dates", ())),
            ppo=PPOConfig(**data.get("ppo", {})),
            runtime=RuntimeConfig(**data.get("runtime", {})),
            curriculum=tuple(data.get("curriculum", ())),
            evaluation=dict(data.get("evaluation", {})),
            improvement=dict(data.get("improvement", {})),
        )

    @classmethod
    def for_test(cls, project_root: Path) -> "ExperimentConfig":
        root = Path(project_root).resolve()
        return cls(
            project_root=root,
            legacy_root=root / "legacy",
            raw_data_root=root / "raw",
            node_json=root / "legacy" / "nodes.json",
            paths_json=root / "legacy" / "paths.json",
            vehicle_parking_json=root / "legacy" / "vehicle_parking.json",
            processed_dir=root / "data" / "processed",
            results_dir=root / "results",
            checkpoints_dir=root / "checkpoints",
        )

    def normalized_dict(self) -> dict[str, Any]:
        return {
            "paths": {
                "project_root": self.project_root.as_posix(),
                "legacy_root": self.legacy_root.as_posix(),
                "raw_data_root": self.raw_data_root.as_posix(),
                "node_json": self.node_json.as_posix(),
                "paths_json": self.paths_json.as_posix(),
                "vehicle_parking_json": self.vehicle_parking_json.as_posix(),
                "excel_files": {
                    key: path.as_posix() for key, path in sorted(self.excel_files.items())
                },
                "processed_dir": self.processed_dir.as_posix(),
                "results_dir": self.results_dir.as_posix(),
                "checkpoints_dir": self.checkpoints_dir.as_posix(),
            },
            "experiment": {
                "seed": self.seed,
                "speed_kmh": self.speed_kmh,
                "vehicle_count": self.vehicle_count,
                "top_k": self.top_k,
                "action_time_features": self.action_time_features,
                "balance_lambda": self.balance_lambda,
                "snap_bbox_margin_m": self.snap_bbox_margin_m,
                "coordinate_cleaning_version": self.coordinate_cleaning_version,
            },
            "splits": {
                "validation_dates": list(self.validation_dates),
                "test_dates": list(self.test_dates),
            },
            "ppo": {name: getattr(self.ppo, name) for name in self.ppo.__slots__},
            "runtime": {
                name: getattr(self.runtime, name) for name in self.runtime.__slots__
            },
            "curriculum": list(self.curriculum),
            "evaluation": dict(self.evaluation),
            "improvement": dict(self.improvement),
        }

    @property
    def normalized_hash(self) -> str:
        payload = json.dumps(
            self.normalized_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def seed_everything(seed: int) -> None:
    """Seed supported RNGs and choose deterministic Torch backends."""

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
