"""Versioned fingerprints for precomputed routing arrays."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np


REQUIRED_CACHE_FIELDS = frozenset(
    {
        "source_hashes",
        "node_json_hash",
        "paths_json_hash",
        "config_hash",
        "projection_threshold_m",
        "gps_exclusion_hash",
        "coordinate_cleaning_version",
        "router_version",
        "router_code_hash",
        "task_ids",
        "speed_kmh",
    }
)


def routing_cache_fingerprint(metadata: Mapping[str, object]) -> str:
    """Return a canonical hash and reject incomplete provenance."""

    missing = REQUIRED_CACHE_FIELDS - set(metadata)
    if missing:
        raise ValueError(f"routing cache metadata is missing {sorted(missing)}")
    canonical = json.dumps(
        dict(metadata), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True, slots=True)
class DailyRoutingCache:
    task_ids: tuple[str, ...]
    loaded_travel_min: np.ndarray
    initial_empty_min: np.ndarray
    successor_empty_min: np.ndarray
    metadata: Mapping[str, object]

    def __post_init__(self) -> None:
        task_count = len(self.task_ids)
        if self.loaded_travel_min.shape != (task_count,):
            raise ValueError("loaded_travel_min shape does not match task_ids")
        if self.initial_empty_min.ndim != 2 or self.initial_empty_min.shape[1] != task_count:
            raise ValueError("initial_empty_min must have shape (vehicles, tasks)")
        if self.successor_empty_min.shape != (task_count, task_count):
            raise ValueError("successor_empty_min must have shape (tasks, tasks)")
        for array in (
            self.loaded_travel_min,
            self.initial_empty_min,
            self.successor_empty_min,
        ):
            if not np.isfinite(array).all() or (array < 0).any():
                raise ValueError("routing arrays must be finite and non-negative")

    @property
    def fingerprint(self) -> str:
        return routing_cache_fingerprint(self.metadata)


def save_routing_cache(path: Path, cache: DailyRoutingCache) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        task_ids=np.asarray(cache.task_ids, dtype=np.str_),
        loaded_travel_min=np.asarray(cache.loaded_travel_min, dtype=np.float64),
        initial_empty_min=np.asarray(cache.initial_empty_min, dtype=np.float64),
        successor_empty_min=np.asarray(cache.successor_empty_min, dtype=np.float64),
        metadata_json=np.asarray(
            json.dumps(dict(cache.metadata), ensure_ascii=False, sort_keys=True), dtype=np.str_
        ),
        fingerprint=np.asarray(cache.fingerprint, dtype=np.str_),
    )


def load_routing_cache(
    path: Path, *, expected_fingerprint: str | None = None
) -> DailyRoutingCache:
    with np.load(Path(path), allow_pickle=False) as payload:
        metadata = json.loads(str(payload["metadata_json"].item()))
        stored_fingerprint = str(payload["fingerprint"].item())
        calculated = routing_cache_fingerprint(metadata)
        if stored_fingerprint != calculated:
            raise ValueError("routing cache fingerprint is corrupt")
        if expected_fingerprint is not None and calculated != expected_fingerprint:
            raise ValueError("stale routing cache fingerprint")
        return DailyRoutingCache(
            task_ids=tuple(str(item) for item in payload["task_ids"].tolist()),
            loaded_travel_min=payload["loaded_travel_min"].copy(),
            initial_empty_min=payload["initial_empty_min"].copy(),
            successor_empty_min=payload["successor_empty_min"].copy(),
            metadata=metadata,
        )
