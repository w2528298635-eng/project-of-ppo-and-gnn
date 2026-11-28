from __future__ import annotations

import numpy as np
import pytest

from vehicle_task_rl.routing.cache import (
    DailyRoutingCache,
    load_routing_cache,
    routing_cache_fingerprint,
    save_routing_cache,
)


def metadata() -> dict[str, object]:
    return {
        "source_hashes": {"excel:tasks": "a"},
        "node_json_hash": "b",
        "paths_json_hash": "c",
        "config_hash": "d",
        "projection_threshold_m": 100.0,
        "gps_exclusion_hash": "e",
        "coordinate_cleaning_version": "v1",
        "router_version": "v1",
        "router_code_hash": "f",
        "task_ids": ["T1", "T2"],
        "speed_kmh": 8.0,
    }


def test_cache_fingerprint_is_stable_for_mapping_order() -> None:
    value = metadata()
    reversed_value = dict(reversed(list(value.items())))
    assert routing_cache_fingerprint(value) == routing_cache_fingerprint(reversed_value)


def test_cache_fingerprint_changes_when_task_order_or_speed_changes() -> None:
    base = metadata()
    task_changed = {**base, "task_ids": ["T2", "T1"]}
    speed_changed = {**base, "speed_kmh": 9.0}

    assert routing_cache_fingerprint(base) != routing_cache_fingerprint(task_changed)
    assert routing_cache_fingerprint(base) != routing_cache_fingerprint(speed_changed)


def test_cache_round_trip_and_stale_rejection(tmp_path) -> None:
    info = metadata()
    cache = DailyRoutingCache(
        task_ids=("T1", "T2"),
        loaded_travel_min=np.array([1.0, 2.0]),
        initial_empty_min=np.array([[3.0, 4.0]]),
        successor_empty_min=np.array([[0.0, 5.0], [6.0, 0.0]]),
        metadata=info,
    )
    path = tmp_path / "cache.npz"
    save_routing_cache(path, cache)

    restored = load_routing_cache(path, expected_fingerprint=cache.fingerprint)
    assert restored.task_ids == cache.task_ids
    np.testing.assert_array_equal(restored.successor_empty_min, cache.successor_empty_min)

    with pytest.raises(ValueError, match="stale"):
        load_routing_cache(path, expected_fingerprint="wrong")
