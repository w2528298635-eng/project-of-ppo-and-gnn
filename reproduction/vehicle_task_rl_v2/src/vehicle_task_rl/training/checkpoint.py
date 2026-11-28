"""Atomic checkpoints with model, optimizer, provenance, and RNG state."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


REQUIRED_METADATA = frozenset(
    {
        "curriculum_stage",
        "curriculum_stage_index",
        "stage_update",
        "trainer_rng_state",
        "update",
        "best_training_score",
        "config_hash",
        "source_hashes",
        "road_hashes",
        "cache_fingerprint",
        "cache_version",
        "normalization_stats",
        "normalization_hash",
        "code_hashes",
    }
)


def _validate_metadata(metadata: Mapping[str, Any]) -> None:
    missing = REQUIRED_METADATA - set(metadata)
    if missing:
        raise ValueError(f"checkpoint metadata is missing {sorted(missing)}")


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    metadata: Mapping[str, Any],
) -> None:
    _validate_metadata(metadata)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "metadata": dict(metadata),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    device: str | torch.device,
) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    metadata = payload["metadata"]
    _validate_metadata(metadata)
    model.load_state_dict(payload["model_state"])
    optimizer.load_state_dict(payload["optimizer_state"])
    rng = payload["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch_cpu"].cpu())
    if torch.cuda.is_available() and rng["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all([state.cpu() for state in rng["torch_cuda"]])
    return dict(metadata)
