from __future__ import annotations

from vehicle_task_rl.data.prepare import (
    deterministic_handling,
    inside_expanded_road_bounds,
    parse_coordinate,
)
from vehicle_task_rl.routing.road_network import RoadNetwork


def test_handling_times_are_bounded_integer_and_repeatable() -> None:
    first = deterministic_handling("TASK-001", 123)
    second = deterministic_handling("TASK-001", 123)
    assert first == second
    assert all(isinstance(value, int) and 5 <= value <= 10 for value in first)


def test_load_and_unload_are_independent_hash_streams() -> None:
    values = [deterministic_handling(f"TASK-{i}", 123) for i in range(50)]
    assert any(load != unload for load, unload in values)
    assert len(set(values)) > 6


def test_changing_task_id_changes_representative_values() -> None:
    values = {deterministic_handling(f"TASK-{i}", 5) for i in range(20)}
    assert len(values) > 1


def test_coordinate_parser_rejects_nonfinite_zero_and_wrong_shape() -> None:
    assert parse_coordinate("121.5,31.2") == (121.5, 31.2)
    assert parse_coordinate("0.0,0.0") is None
    assert parse_coordinate("nan,31") is None
    assert parse_coordinate("121") is None
    assert parse_coordinate(None) is None


def test_hard_bounds_filter_uses_meter_margin() -> None:
    road = RoadNetwork.from_metric(
        nodes={"A": (0.0, 0.0), "B": (100.0, 0.0)},
        edges=[("A", "B", 100.0)],
    )
    assert inside_expanded_road_bounds(road, 50.0, 10.0, margin_m=20.0)
    assert not inside_expanded_road_bounds(road, 50.0, 30.0, margin_m=20.0)
