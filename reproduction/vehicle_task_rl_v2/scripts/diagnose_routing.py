"""Read-only diagnostic for legacy road topology and historical GPS projection."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.data.raw import load_raw_tasks
from vehicle_task_rl.routing.road_network import RoadNetwork


def parse_coordinate(value: object) -> tuple[float, float] | None:
    try:
        parts = [part.strip() for part in str(value).split(",")]
        if len(parts) != 2:
            return None
        lon, lat = map(float, parts)
        if not (math.isfinite(lon) and math.isfinite(lat)) or (lon == 0 and lat == 0):
            return None
        return lon, lat
    except (TypeError, ValueError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    cfg = ExperimentConfig.load(args.config)
    road = RoadNetwork.from_legacy(cfg.node_json, cfg.paths_json)
    tasks = load_raw_tasks(cfg)
    parsed: list[tuple[str, float, float]] = []
    invalid = 0
    for row in tasks.itertuples(index=False):
        task_id = str(getattr(row, "任务编号"))
        for suffix, raw in (("origin", getattr(row, "实际起点")), ("destination", getattr(row, "实际终点"))):
            coordinate = parse_coordinate(raw)
            if coordinate is None:
                invalid += 1
                continue
            parsed.append((f"{task_id}:{suffix}", *coordinate))
            if len(parsed) >= args.limit:
                break
        if len(parsed) >= args.limit:
            break
    points = [road.project(point_id, lon, lat) for point_id, lon, lat in parsed]
    distances = np.asarray([point.snap_distance_m for point in points])
    payload: dict[str, object] = {
        "nodes": road.graph.number_of_nodes(),
        "edges": road.graph.number_of_edges(),
        "connected_components": nx.number_connected_components(road.graph),
        "parsed_endpoints": len(points),
        "invalid_endpoints_seen": invalid,
        "snap_distance_m_quantiles": {
            str(q): float(np.quantile(distances, q)) for q in (0, 0.25, 0.5, 0.75, 1)
        },
    }
    if len(points) >= 2:
        forward = road.distance_m(points[0], points[-1])
        reverse = road.distance_m(points[-1], points[0])
        payload["symmetry_difference_m"] = abs(forward - reverse)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
