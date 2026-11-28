"""A V3 route lookup must be made of sealed observed road times, never guesses."""

from dataclasses import replace

import numpy as np
import pytest

from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.rebuild.route_evidence import RouteEvidence, validate_routing_cache
from vehicle_task_rl.routing.cache import DailyRoutingCache


def one_task_day():
    task = Task("task", "work", "haul", "truck", 1.0,
                1.0, 2.0, 3.0, 4.0, 10.0, 1.5, 10.0)
    vehicle = Vehicle("vehicle", "truck", 2.0, "park", 5.0, 6.0)
    return DailyInstance("train-day", DatasetSplit.TRAIN, (vehicle,), (task,),
                         ((2.5,),), ((0.0,),), 30.0)


def test_route_evidence_excludes_artificial_diagonal_and_refuses_missing_pair():
    routes = RouteEvidence()
    routes.observe_day(one_task_day())
    assert routes.time((1.0, 2.0), (3.0, 4.0)) == 1.5
    assert routes.contains((1.0, 2.0), (3.0, 4.0)) is True
    assert routes.time((5.0, 6.0), (1.0, 2.0)) == 2.5
    assert routes.contains((3.0, 4.0), (1.0, 2.0)) is False
    with pytest.raises(KeyError, match="unobserved road route"):
        routes.time((3.0, 4.0), (1.0, 2.0))


def test_route_evidence_rejects_conflicting_observation_or_test_day():
    routes = RouteEvidence()
    day = one_task_day()
    routes.observe_day(day)
    conflict = replace(day, tasks=(replace(day.tasks[0], loaded_travel_min=1.6),))
    with pytest.raises(ValueError, match="conflicting road time"):
        routes.observe_day(conflict)
    with pytest.raises(ValueError, match="TRAIN"):
        RouteEvidence().observe_day(replace(day, split=DatasetSplit.TEST))


def test_cache_must_match_day_matrices_and_sealed_road_identity():
    day = one_task_day()
    cache = DailyRoutingCache(("task",), np.array([1.5]),
                              np.array([[2.5]]), np.array([[0.0]]),
                              {"node_json_hash": "node", "paths_json_hash": "roads"})
    validate_routing_cache(day, cache, expected_node_hash="node",
                           expected_paths_hash="roads")
    with pytest.raises(ValueError, match="cache"):
        validate_routing_cache(day, replace(cache, loaded_travel_min=np.array([1.6])),
                               expected_node_hash="node", expected_paths_hash="roads")
    with pytest.raises(ValueError, match="cache"):
        validate_routing_cache(day, cache, expected_node_hash="wrong",
                               expected_paths_hash="roads")


def test_missing_route_can_only_be_composed_from_observed_segments():
    routes = RouteEvidence()
    a, b, c, isolated = (0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)
    routes.observe_segment(a, b, 2.0)
    routes.observe_segment(b, c, 3.0)
    composed = routes.composed_path(a, c)
    assert composed["minutes"] == 5.0
    assert composed["path"] == [a, b, c]
    assert composed["segment_count"] == 2
    assert routes.travel(a, c) == {"minutes": 5.0, "mode": "composed", "segment_count": 2}
    assert routes.travel(a, b) == {"minutes": 2.0, "mode": "observed", "segment_count": 1}
    assert routes.travel(isolated, isolated) == {
        "minutes": 0.0, "mode": "same_coordinate_zero", "segment_count": 0}
    with pytest.raises(KeyError, match="no observed road path"):
        routes.composed_path(a, isolated)


def test_observed_direct_time_is_preserved_even_if_composition_differs():
    routes = RouteEvidence()
    a, b, c = (0.0, 0.0), (1.0, 0.0), (2.0, 0.0)
    routes.observe_segment(a, b, 2.0)
    routes.observe_segment(b, c, 3.0)
    routes.observe_segment(a, c, 10.0)
    assert routes.time(a, c) == 10.0
    assert routes.composed_path(a, c, exclude_direct=True)["minutes"] == 5.0
