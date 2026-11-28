"""A sparse road-time lookup reconstructed only from sealed TRAIN day matrices."""

import math
import heapq
from collections import defaultdict

import numpy as np


def _coordinate(lon, lat):
    pair = (float(lon), float(lat))
    if not all(math.isfinite(value) for value in pair):
        raise ValueError("nonfinite route coordinate")
    return pair


class RouteEvidence:
    def __init__(self):
        self._minutes = {}
        self._adjacency = None
        self._composed_cache = {}
        self.observation_count = 0
        self.day_count = 0

    @property
    def unique_pair_count(self):
        return len(self._minutes)

    @property
    def unique_coordinate_count(self):
        return len({point for pair in self._minutes for point in pair})

    def _observe(self, source, target, minutes):
        key = (source, target)
        value = float(minutes)
        if not math.isfinite(value) or value < 0:
            raise ValueError("nonfinite or negative road time")
        prior = self._minutes.get(key)
        if prior is not None and not math.isclose(prior, value, rel_tol=0, abs_tol=1e-8):
            raise ValueError("conflicting road time for identical coordinate pair")
        self._minutes[key] = value
        self._adjacency = None
        if self._composed_cache:
            self._composed_cache.clear()
        self.observation_count += 1

    def observe_segment(self, source, target, minutes):
        """Add one already-authenticated road segment (unit fixtures use this)."""
        self._observe(_coordinate(*source), _coordinate(*target), minutes)

    def observe_day(self, day):
        if day.split.value != "train":
            raise ValueError("route reconstruction accepts sealed TRAIN days only")
        n = day.n_tasks
        if len(day.initial_empty_min) != len(day.vehicles) or any(
                len(row) != n for row in day.initial_empty_min):
            raise ValueError("invalid initial routing matrix")
        if len(day.successor_empty_min) != n or any(
                len(row) != n for row in day.successor_empty_min):
            raise ValueError("invalid successor routing matrix")
        origins = [_coordinate(task.origin_lon, task.origin_lat) for task in day.tasks]
        destinations = [_coordinate(task.destination_lon, task.destination_lat) for task in day.tasks]
        for index, task in enumerate(day.tasks):
            self._observe(origins[index], destinations[index], task.loaded_travel_min)
        for vehicle_index, vehicle in enumerate(day.vehicles):
            start = _coordinate(vehicle.initial_lon, vehicle.initial_lat)
            for task_index in range(n):
                self._observe(start, origins[task_index],
                              day.initial_empty_min[vehicle_index][task_index])
        for first in range(n):
            for second in range(n):
                if first != second:
                    self._observe(destinations[first], origins[second],
                                  day.successor_empty_min[first][second])
        self.day_count += 1

    def time(self, source, target):
        key = (_coordinate(*source), _coordinate(*target))
        try:
            return self._minutes[key]
        except KeyError as exc:
            raise KeyError("unobserved road route coordinate pair") from exc

    def contains(self, source, target):
        return (_coordinate(*source), _coordinate(*target)) in self._minutes

    def travel(self, source, target):
        """Return direct evidence or an explicitly labelled composed path."""
        first, second = _coordinate(*source), _coordinate(*target)
        if (first, second) in self._minutes:
            return {"minutes": self._minutes[first, second],
                    "mode": "observed", "segment_count": 1}
        if first == second:
            return {"minutes": 0.0, "mode": "same_coordinate_zero",
                    "segment_count": 0}
        key = (first, second)
        if key not in self._composed_cache:
            path = self.composed_path(first, second)
            self._composed_cache[key] = {"minutes": path["minutes"],
                                         "mode": "composed",
                                         "segment_count": path["segment_count"]}
        return dict(self._composed_cache[key])

    def composed_path(self, source, target, *, exclude_direct=False):
        """Find a concatenation of observed road journeys; never estimate a link."""
        start, goal = _coordinate(*source), _coordinate(*target)
        if self._adjacency is None:
            adjacency = defaultdict(list)
            for (first, second), minutes in self._minutes.items():
                adjacency[first].append((second, minutes))
            self._adjacency = {first: sorted(edges) for first, edges in adjacency.items()}
        queue = [(0.0, start)]
        best = {start: 0.0}
        previous = {}
        while queue:
            minutes, point = heapq.heappop(queue)
            if minutes != best[point]:
                continue
            if point == goal:
                path = [goal]
                while path[-1] != start:
                    path.append(previous[path[-1]])
                path.reverse()
                return {"minutes": minutes, "path": path,
                        "segment_count": len(path) - 1}
            for following, edge_min in self._adjacency.get(point, ()):
                if exclude_direct and point == start and following == goal:
                    continue
                candidate = minutes + edge_min
                if candidate < best.get(following, math.inf):
                    best[following] = candidate
                    previous[following] = point
                    heapq.heappush(queue, (candidate, following))
        raise KeyError("no observed road path connects coordinate pair")


def validate_routing_cache(day, cache, *, expected_node_hash: str,
                           expected_paths_hash: str):
    if (cache.metadata.get("node_json_hash") != expected_node_hash or
            cache.metadata.get("paths_json_hash") != expected_paths_hash or
            cache.task_ids != tuple(task.task_id for task in day.tasks)):
        raise ValueError("sealed routing cache identity differs from day")
    arrays = ((cache.loaded_travel_min,
               np.asarray([task.loaded_travel_min for task in day.tasks], dtype=np.float64)),
              (cache.initial_empty_min, np.asarray(day.initial_empty_min, dtype=np.float64)),
              (cache.successor_empty_min, np.asarray(day.successor_empty_min, dtype=np.float64)))
    if any(a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=1e-8)
           for a, b in arrays):
        raise ValueError("sealed routing cache values differ from day matrices")
