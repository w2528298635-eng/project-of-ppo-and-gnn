from __future__ import annotations

import networkx as nx
import pytest

from vehicle_task_rl.routing.road_network import (
    RoadNetwork,
    lonlat_to_xy,
    xy_to_lonlat,
)


def line_road() -> RoadNetwork:
    return RoadNetwork.from_metric(
        nodes={"A": (0.0, 0.0), "B": (100.0, 0.0), "C": (200.0, 0.0)},
        edges=[("A", "B", 100.0), ("B", "C", 100.0)],
    )


def test_same_edge_uses_direct_along_edge_distance() -> None:
    road = line_road()
    p = road.project_xy("P", 20.0, 0.0)
    q = road.project_xy("Q", 70.0, 0.0)

    assert road.distance_m(p, q) == pytest.approx(50.0)


def test_access_segments_are_included() -> None:
    road = line_road()
    p = road.project_xy("P", 20.0, 3.0)
    q = road.project_xy("Q", 70.0, -4.0)

    assert p.snap_distance_m == pytest.approx(3.0)
    assert q.snap_distance_m == pytest.approx(4.0)
    assert road.distance_m(p, q) == pytest.approx(57.0)


def test_identical_offroad_coordinates_have_zero_distance():
    road=line_road()
    p=road.project_xy('point-one',20.,3.)
    q=road.project_xy('point-two',20.,3.)
    assert road.distance_m(p,q)==0


def test_different_edges_route_through_shared_endpoint_and_are_symmetric() -> None:
    road = line_road()
    p = road.project_xy("P", 20.0, 0.0)
    q = road.project_xy("Q", 170.0, 0.0)

    assert road.distance_m(p, q) == pytest.approx(150.0)
    assert road.distance_m(q, p) == pytest.approx(150.0)


def test_projection_clamps_to_segment_endpoint() -> None:
    road = RoadNetwork.from_metric(
        nodes={"A": (0.0, 0.0), "B": (100.0, 0.0)},
        edges=[("A", "B", 100.0)],
    )
    point = road.project_xy("outside", -20.0, 0.0)

    assert point.fraction == pytest.approx(0.0)
    assert point.snap_distance_m == pytest.approx(20.0)


def test_lonlat_xy_round_trip_is_consistent() -> None:
    lon0, lat0 = 121.63, 31.34
    xy = lonlat_to_xy(121.631, 31.341, lon0, lat0)
    lon, lat = xy_to_lonlat(*xy, lon0, lat0)

    assert lon == pytest.approx(121.631)
    assert lat == pytest.approx(31.341)


def test_disconnected_road_raises_no_path() -> None:
    road = RoadNetwork.from_metric(
        nodes={"A": (0.0, 0.0), "B": (100.0, 0.0), "C": (300.0, 0.0), "D": (400.0, 0.0)},
        edges=[("A", "B", 100.0), ("C", "D", 100.0)],
    )
    p = road.project_xy("P", 20.0, 0.0)
    q = road.project_xy("Q", 380.0, 0.0)

    with pytest.raises(nx.NetworkXNoPath):
        road.distance_m(p, q)


def test_snap_threshold_is_robust_and_never_below_100m() -> None:
    assert RoadNetwork.fit_snap_threshold([1.0, 2.0, 3.0, 4.0]) == 100.0
    assert RoadNetwork.fit_snap_threshold([1.0, 2.0, 3.0, 1000.0]) > 100.0
