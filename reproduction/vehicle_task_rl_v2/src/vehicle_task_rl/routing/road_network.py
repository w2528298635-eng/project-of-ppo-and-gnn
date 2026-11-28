"""Read-only undirected road graph with edge-based GPS projection."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import networkx as nx
import numpy as np


ROUTER_VERSION = "edge_projection_undirected_v2_same_coordinate_zero"


def lonlat_to_xy(
    lon: float, lat: float, lon0: float, lat0: float
) -> tuple[float, float]:
    cos_lat0 = math.cos(math.radians(lat0))
    return (
        (lon - lon0) * 111_320.0 * max(cos_lat0, 1e-6),
        (lat - lat0) * 111_320.0,
    )


def xy_to_lonlat(
    x: float, y: float, lon0: float, lat0: float
) -> tuple[float, float]:
    cos_lat0 = math.cos(math.radians(lat0))
    return (
        lon0 + x / (111_320.0 * max(cos_lat0, 1e-6)),
        lat0 + y / 111_320.0,
    )


def _project_segment(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> tuple[tuple[float, float], float, float]:
    px, py = point
    ax, ay = start
    bx, by = end
    dx, dy = bx - ax, by - ay
    denominator = dx * dx + dy * dy
    if denominator <= 1e-15:
        return start, math.hypot(px - ax, py - ay), 0.0
    fraction = ((px - ax) * dx + (py - ay) * dy) / denominator
    fraction = max(0.0, min(1.0, fraction))
    projected = (ax + fraction * dx, ay + fraction * dy)
    return projected, math.hypot(px - projected[0], py - projected[1]), fraction


@dataclass(frozen=True, slots=True)
class ProjectedPoint:
    point_id: str
    lon: float
    lat: float
    edge_u: str
    edge_v: str
    fraction: float
    snap_distance_m: float
    projected_x: float
    projected_y: float


class RoadNetwork:
    """An immutable-coordinate, undirected NetworkX routing adapter."""

    def __init__(
        self,
        graph: nx.Graph,
        node_xy: Mapping[str, tuple[float, float]],
        *,
        lon0: float,
        lat0: float,
        metric_coordinates: bool = False,
    ) -> None:
        if graph.number_of_edges() == 0:
            raise ValueError("road graph must contain at least one edge")
        self.graph = nx.freeze(nx.Graph(graph))
        self.node_xy = dict(node_xy)
        self.lon0 = float(lon0)
        self.lat0 = float(lat0)
        self.metric_coordinates = metric_coordinates
        self._edges = tuple(
            sorted(
                (
                    min(str(u), str(v)),
                    max(str(u), str(v)),
                    float(data["weight"]),
                )
                for u, v, data in self.graph.edges(data=True)
            )
        )
        self._shortest = {
            str(source): {str(target): float(distance) for target, distance in targets.items()}
            for source, targets in nx.all_pairs_dijkstra_path_length(self.graph, weight="weight")
        }

    @classmethod
    def from_metric(
        cls,
        nodes: Mapping[str, tuple[float, float]],
        edges: Iterable[tuple[str, str, float]],
    ) -> "RoadNetwork":
        graph = nx.Graph()
        for node_id in nodes:
            graph.add_node(str(node_id))
        for u, v, distance in edges:
            if distance < 0:
                raise ValueError("road distance cannot be negative")
            graph.add_edge(str(u), str(v), weight=float(distance))
        return cls(graph, nodes, lon0=0.0, lat0=0.0, metric_coordinates=True)

    @classmethod
    def from_legacy(cls, node_json: Path, paths_json: Path) -> "RoadNetwork":
        """Read legacy JSON without importing GUI code or writing any legacy file."""

        nodes_data = json.loads(Path(node_json).read_text(encoding="utf-8"))
        paths_data = json.loads(Path(paths_json).read_text(encoding="utf-8"))
        lonlat: dict[str, tuple[float, float]] = {}
        for top in nodes_data:
            top_name = str(top.get("loc_name", "")).strip()
            center = top.get("center_location") or {}
            if "lon" in center and "lat" in center:
                lonlat[f"_TOP_/{top_name}"] = (float(center["lon"]), float(center["lat"]))
            else:
                points = top.get("locations") or []
                valid = [
                    (float(point["lon"]), float(point["lat"]))
                    for point in points
                    if "lon" in point and "lat" in point
                ]
                if valid:
                    lonlat[f"_TOP_/{top_name}"] = (
                        sum(point[0] for point in valid) / len(valid),
                        sum(point[1] for point in valid) / len(valid),
                    )
            for child in top.get("children") or []:
                locations = child.get("locations") or []
                if not locations:
                    continue
                point = locations[0]
                if "lon" in point and "lat" in point:
                    child_name = str(child.get("loc_name", "")).strip()
                    lonlat[f"{top_name}/{child_name}"] = (
                        float(point["lon"]),
                        float(point["lat"]),
                    )

        for value in paths_data.get("virtual_nodes", []):
            lonlat[str(value["node_id"])] = (float(value["lon"]), float(value["lat"]))
        for index, value in enumerate(paths_data.get("rays", []), start=1):
            lonlat[f"射线终点/r{index}"] = (
                float(value["end_lon"]),
                float(value["end_lat"]),
            )

        used = []
        graph = nx.Graph()
        for value in paths_data.get("edges", []):
            u, v = str(value["from"]), str(value["to"])
            if u not in lonlat or v not in lonlat:
                continue
            distance = float(value["distance_m"])
            if graph.has_edge(u, v):
                graph[u][v]["weight"] = min(graph[u][v]["weight"], distance)
            else:
                graph.add_edge(u, v, weight=distance)
            used.extend((u, v))
        for index, value in enumerate(paths_data.get("rays", []), start=1):
            u, v = str(value["from"]), f"射线终点/r{index}"
            if u in lonlat and v in lonlat:
                graph.add_edge(u, v, weight=float(value["length_m"]))
                used.extend((u, v))
        if not used:
            raise ValueError("legacy road JSON produced no valid edges")
        lon0 = sum(lonlat[node][0] for node in set(used)) / len(set(used))
        lat0 = sum(lonlat[node][1] for node in set(used)) / len(set(used))
        node_xy = {
            node: lonlat_to_xy(*lonlat[node], lon0, lat0) for node in set(used)
        }
        return cls(graph, node_xy, lon0=lon0, lat0=lat0)

    def project(self, point_id: str, lon: float, lat: float) -> ProjectedPoint:
        x, y = self.to_xy(float(lon), float(lat))
        return self._project(point_id, float(lon), float(lat), x, y)

    def to_xy(self, lon: float, lat: float) -> tuple[float, float]:
        return lonlat_to_xy(float(lon), float(lat), self.lon0, self.lat0)

    def project_xy(self, point_id: str, x: float, y: float) -> ProjectedPoint:
        if not self.metric_coordinates:
            lon, lat = xy_to_lonlat(x, y, self.lon0, self.lat0)
        else:
            lon, lat = float(x), float(y)
        return self._project(point_id, lon, lat, float(x), float(y))

    def _project(
        self, point_id: str, lon: float, lat: float, x: float, y: float
    ) -> ProjectedPoint:
        best: tuple[float, str, str, float, float, float] | None = None
        for u, v, _ in self._edges:
            projected, distance, fraction = _project_segment(
                (x, y), self.node_xy[u], self.node_xy[v]
            )
            candidate = (distance, u, v, fraction, projected[0], projected[1])
            if best is None or candidate < best:
                best = candidate
        assert best is not None
        distance, u, v, fraction, px, py = best
        return ProjectedPoint(
            point_id=str(point_id),
            lon=lon,
            lat=lat,
            edge_u=u,
            edge_v=v,
            fraction=fraction,
            snap_distance_m=distance,
            projected_x=px,
            projected_y=py,
        )

    @staticmethod
    def fit_snap_threshold(values: Sequence[float] | Sequence[ProjectedPoint]) -> float:
        distances = np.asarray(
            [
                value.snap_distance_m if isinstance(value, ProjectedPoint) else float(value)
                for value in values
            ],
            dtype=np.float64,
        )
        if distances.size == 0 or not np.isfinite(distances).all():
            raise ValueError("snap distances must be finite and non-empty")
        q1, q3 = np.quantile(distances, [0.25, 0.75])
        return max(100.0, float(q3 + 3.0 * (q3 - q1)))

    def distance_m(self, start: ProjectedPoint, end: ProjectedPoint) -> float:
        if (start.lon, start.lat) == (end.lon, end.lat):
            return 0.0

        def endpoint_costs(point: ProjectedPoint) -> tuple[tuple[str, float], ...]:
            weight = float(self.graph[point.edge_u][point.edge_v]["weight"])
            return (
                (point.edge_u, point.fraction * weight),
                (point.edge_v, (1.0 - point.fraction) * weight),
            )

        candidates: list[float] = []
        if {start.edge_u, start.edge_v} == {end.edge_u, end.edge_v}:
            start_fraction = start.fraction
            end_fraction = end.fraction
            if (start.edge_u, start.edge_v) != (end.edge_u, end.edge_v):
                end_fraction = 1.0 - end_fraction
            edge_weight = float(self.graph[start.edge_u][start.edge_v]["weight"])
            candidates.append(abs(start_fraction - end_fraction) * edge_weight)

        for u, start_partial in endpoint_costs(start):
            for v, end_partial in endpoint_costs(end):
                middle = self._shortest.get(u, {}).get(v)
                if middle is None:
                    continue
                candidates.append(start_partial + middle + end_partial)
        if not candidates:
            raise nx.NetworkXNoPath(
                f"no path between projections {start.point_id!r} and {end.point_id!r}"
            )
        return start.snap_distance_m + min(candidates) + end.snap_distance_m

    @property
    def bounds_xy(self) -> tuple[float, float, float, float]:
        xs = [value[0] for value in self.node_xy.values()]
        ys = [value[1] for value in self.node_xy.values()]
        return min(xs), min(ys), max(xs), max(ys)
