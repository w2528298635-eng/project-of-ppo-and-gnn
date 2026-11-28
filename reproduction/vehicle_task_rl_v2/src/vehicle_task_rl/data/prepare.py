"""Deterministic preprocessing primitives used by the preparation CLI."""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from vehicle_task_rl.baselines import ect_reference
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.data.raw import load_active_vehicles, load_raw_tasks, parse_tonnage, source_hashes
from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.instances.due_dates import generate_due_dates
from vehicle_task_rl.routing.cache import DailyRoutingCache, save_routing_cache
from vehicle_task_rl.routing.road_network import RoadNetwork


def _integer_stream(task_id: str, seed: int, stream: str) -> int:
    payload = f"{seed}|{task_id}|{stream}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def deterministic_handling(task_id: str, seed: int) -> tuple[int, int]:
    """Generate independent, stable inclusive integers in [5, 10]."""

    load = 5 + _integer_stream(str(task_id), seed, "load") % 6
    unload = 5 + _integer_stream(str(task_id), seed, "unload") % 6
    return load, unload


def parse_coordinate(value: object) -> tuple[float, float] | None:
    try:
        parts = [part.strip() for part in str(value).split(",")]
        if len(parts) != 2:
            return None
        lon, lat = map(float, parts)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lon) and math.isfinite(lat)):
        return None
    if lon == 0.0 and lat == 0.0:
        return None
    return lon, lat


def inside_expanded_road_bounds(
    road: RoadNetwork, lon: float, lat: float, *, margin_m: float
) -> bool:
    x, y = (float(lon), float(lat)) if road.metric_coordinates else road.to_xy(lon, lat)
    min_x, min_y, max_x, max_y = road.bounds_xy
    return (
        min_x - margin_m <= x <= max_x + margin_m
        and min_y - margin_m <= y <= max_y + margin_m
    )


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    raw_task_count: int
    qualified_date_count: int
    pre_snap_valid_count: int
    retained_task_count: int
    snap_threshold_m: float
    split_counts: dict[str, int]
    instance_files: tuple[str, ...]


def _parking_coordinates(node_json: Path) -> dict[str, tuple[float, float]]:
    source = json.loads(Path(node_json).read_text(encoding="utf-8"))
    names = {"A": "集配中心", "B": "0号平台", "C": "5号码头"}
    result: dict[str, tuple[float, float]] = {}
    for top in source:
        label = next((key for key, name in names.items() if top.get("loc_name") == name), None)
        if label is None:
            continue
        center = top.get("center_location") or {}
        if "lon" in center and "lat" in center:
            result[label] = (float(center["lon"]), float(center["lat"]))
            continue
        points = top.get("locations") or []
        coordinates = [parse_coordinate(f"{p.get('lon')},{p.get('lat')}") for p in points]
        coordinates = [value for value in coordinates if value is not None]
        if coordinates:
            result[label] = (
                sum(value[0] for value in coordinates) / len(coordinates),
                sum(value[1] for value in coordinates) / len(coordinates),
            )
    if set(result) != {"A", "B", "C"}:
        raise ValueError(f"parking coordinates missing labels {sorted({'A','B','C'} - set(result))}")
    return result


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_for(date_value: str, cfg: ExperimentConfig) -> DatasetSplit:
    if date_value in cfg.validation_dates:
        return DatasetSplit.VALIDATION
    if date_value in cfg.test_dates:
        return DatasetSplit.TEST
    return DatasetSplit.TRAIN


def _clean_rows(
    raw: pd.DataFrame,
    vehicles: tuple[Vehicle, ...],
    road: RoadNetwork,
    cfg: ExperimentConfig,
) -> tuple[pd.DataFrame, list[dict[str, Any]], int]:
    dated = raw.copy()
    dated["_date"] = pd.to_datetime(dated["实际开始"], errors="coerce").dt.strftime("%Y-%m-%d")
    day_counts = dated["_date"].value_counts()
    qualified_dates = set(day_counts[day_counts >= 20].index.dropna())
    exclusions: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for _, row in dated.iterrows():
        task_id = str(row.get("任务编号", "")).strip()
        date_value = row.get("_date")
        reason = None
        if not task_id or task_id.lower() == "nan":
            reason = "missing_task_id"
        elif task_id in seen:
            reason = "duplicate_task_id"
        elif date_value not in qualified_dates:
            reason = "daily_raw_count_below_20"
        seen.add(task_id)
        category = str(row.get("车辆类型", "")).strip()
        tonnage = parse_tonnage(row.get("车辆规格"))
        origin = parse_coordinate(row.get("实际起点"))
        destination = parse_coordinate(row.get("实际终点"))
        if reason is None and tonnage is None:
            reason = "invalid_minimum_tonnage"
        if reason is None and (origin is None or destination is None):
            reason = "invalid_or_zero_coordinate"
        if reason is None and not any(
            vehicle.category == category and vehicle.tonnage >= float(tonnage)
            for vehicle in vehicles
        ):
            reason = "no_compatible_vehicle"
        if reason is None and (
            not inside_expanded_road_bounds(road, *origin, margin_m=cfg.snap_bbox_margin_m)
            or not inside_expanded_road_bounds(
                road, *destination, margin_m=cfg.snap_bbox_margin_m
            )
        ):
            reason = "outside_road_bbox_margin"
        if reason is not None:
            exclusions.append({"task_id": task_id, "date": date_value, "reason": reason})
            continue
        records.append(
            {
                "task_id": task_id,
                "work_order_id": str(row.get("工单编号", "")).strip(),
                "task_type": str(row.get("工单类型", "")).strip(),
                "required_category": category,
                "minimum_tonnage": float(tonnage),
                "origin_lon": origin[0],
                "origin_lat": origin[1],
                "destination_lon": destination[0],
                "destination_lat": destination[1],
                "date": str(date_value),
                "split": _split_for(str(date_value), cfg).value,
            }
        )
    return pd.DataFrame(records), exclusions, len(qualified_dates)


def _time_min(distance_m: float, speed_kmh: float) -> float:
    return float(distance_m) * 60.0 / (float(speed_kmh) * 1000.0)


def _normalization(instances: list[DailyInstance]) -> dict[str, Any]:
    training = list(instances)
    if not training:
        raise ValueError("no instances remain after cleaning")
    vehicles = training[0].vehicles
    tasks = [task for instance in training for task in instance.tasks]
    empty = np.concatenate(
        [
            np.asarray(instance.initial_empty_min).ravel()
            for instance in training
        ]
        + [np.asarray(instance.successor_empty_min).ravel() for instance in training]
    )
    values: dict[str, np.ndarray] = {
        "vehicle_tonnage": np.asarray([v.tonnage for v in vehicles]),
        "vehicle_available": np.asarray([0.0, *[i.h_ref for i in training]]),
        "vehicle_workload": np.asarray([0.0, *[i.h_ref for i in training]]),
        "longitude": np.asarray(
            [v.initial_lon for v in vehicles]
            + [task.origin_lon for task in tasks]
            + [task.destination_lon for task in tasks]
        ),
        "latitude": np.asarray(
            [v.initial_lat for v in vehicles]
            + [task.origin_lat for task in tasks]
            + [task.destination_lat for task in tasks]
        ),
        "minimum_tonnage": np.asarray([task.minimum_tonnage for task in tasks]),
        "load_min": np.asarray([task.load_min for task in tasks]),
        "loaded_travel_min": np.asarray([task.loaded_travel_min for task in tasks]),
        "unload_min": np.asarray([task.unload_min for task in tasks]),
        "due_min": np.asarray([task.due_min for task in tasks]),
        "empty_travel_min": empty,
    }
    return {
        "vehicle_categories": sorted({vehicle.category for vehicle in vehicles}),
        "task_types": sorted({task.task_type for task in tasks}),
        "continuous_mean": {key: float(value.mean()) for key, value in values.items()},
        "continuous_std": {
            key: max(float(value.std()), 1e-8) for key, value in values.items()
        },
    }


def prepare_dataset(cfg: ExperimentConfig) -> DatasetManifest:
    before = source_hashes(cfg)
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    audit_dir = cfg.project_root / "data" / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    road = RoadNetwork.from_legacy(cfg.node_json, cfg.paths_json)
    raw = load_raw_tasks(cfg)
    base_vehicles = load_active_vehicles(cfg)
    parking = _parking_coordinates(cfg.node_json)
    vehicles = tuple(
        replace(
            vehicle,
            initial_lon=parking[vehicle.parking_label][0],
            initial_lat=parking[vehicle.parking_label][1],
        )
        for vehicle in base_vehicles
    )
    clean, exclusions, qualified_count = _clean_rows(raw, vehicles, road, cfg)
    pre_snap_count = len(clean)
    train_rows = clean[clean["split"] == DatasetSplit.TRAIN.value]
    train_distances = []
    for row in train_rows.itertuples(index=False):
        train_distances.extend(
            (
                road.project(f"{row.task_id}:origin", row.origin_lon, row.origin_lat).snap_distance_m,
                road.project(
                    f"{row.task_id}:destination", row.destination_lon, row.destination_lat
                ).snap_distance_m,
            )
        )
    snap_threshold = road.fit_snap_threshold(train_distances)
    retained_rows: list[dict[str, Any]] = []
    projected: dict[str, tuple[Any, Any]] = {}
    for row in clean.itertuples(index=False):
        origin = road.project(f"{row.task_id}:origin", row.origin_lon, row.origin_lat)
        destination = road.project(
            f"{row.task_id}:destination", row.destination_lon, row.destination_lat
        )
        if max(origin.snap_distance_m, destination.snap_distance_m) > snap_threshold:
            exclusions.append(
                {
                    "task_id": row.task_id,
                    "date": row.date,
                    "reason": "snap_distance_exceeds_train_threshold",
                    "origin_snap_m": origin.snap_distance_m,
                    "destination_snap_m": destination.snap_distance_m,
                }
            )
            continue
        retained_rows.append(row._asdict())
        projected[row.task_id] = (origin, destination)
    retained = pd.DataFrame(retained_rows).sort_values(["date", "task_id"]).reset_index(drop=True)
    exclusion_payload = json.dumps(exclusions, ensure_ascii=False, sort_keys=True).encode("utf-8")
    exclusion_hash = _sha256_bytes(exclusion_payload)
    pd.DataFrame(exclusions).to_csv(audit_dir / "task_exclusions.csv", index=False, encoding="utf-8-sig")
    retained.to_csv(cfg.processed_dir / "retained_tasks.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([asdict(vehicle) for vehicle in vehicles]).to_csv(
        cfg.processed_dir / "vehicles.csv", index=False, encoding="utf-8-sig"
    )

    parking_points = {
        label: road.project(f"parking:{label}", *coordinates)
        for label, coordinates in parking.items()
    }
    source_manifest = before
    router_code = Path(__file__).parents[1] / "routing" / "road_network.py"
    instance_files: list[str] = []
    instances: list[DailyInstance] = []
    for date_value, day in retained.groupby("date", sort=True):
        day = day.sort_values("task_id").reset_index(drop=True)
        tasks: list[Task] = []
        origin_points, destination_points = [], []
        for row in day.itertuples(index=False):
            load, unload = deterministic_handling(row.task_id, cfg.seed)
            origin, destination = projected[row.task_id]
            try:
                loaded = _time_min(road.distance_m(origin, destination), cfg.speed_kmh)
            except nx.NetworkXNoPath:
                raise ValueError(f"retained task {row.task_id} has no loaded route") from None
            tasks.append(
                Task(
                    task_id=row.task_id,
                    work_order_id=row.work_order_id,
                    task_type=row.task_type,
                    required_category=row.required_category,
                    minimum_tonnage=float(row.minimum_tonnage),
                    origin_lon=float(row.origin_lon),
                    origin_lat=float(row.origin_lat),
                    destination_lon=float(row.destination_lon),
                    destination_lat=float(row.destination_lat),
                    load_min=float(load),
                    loaded_travel_min=loaded,
                    unload_min=float(unload),
                )
            )
            origin_points.append(origin)
            destination_points.append(destination)
        task_count = len(tasks)
        initial = np.empty((len(vehicles), task_count), dtype=np.float64)
        for vehicle_index, vehicle in enumerate(vehicles):
            start = parking_points[vehicle.parking_label]
            for task_index, origin in enumerate(origin_points):
                initial[vehicle_index, task_index] = _time_min(
                    road.distance_m(start, origin), cfg.speed_kmh
                )
        successor = np.zeros((task_count, task_count), dtype=np.float64)
        for source_index, destination in enumerate(destination_points):
            for target_index, origin in enumerate(origin_points):
                if source_index != target_index:
                    successor[source_index, target_index] = _time_min(
                        road.distance_m(destination, origin), cfg.speed_kmh
                    )
        split = _split_for(str(date_value), cfg)
        provisional = DailyInstance(
            instance_id=str(date_value),
            split=split,
            vehicles=vehicles,
            tasks=tuple(tasks),
            initial_empty_min=tuple(tuple(float(x) for x in row) for row in initial),
            successor_empty_min=tuple(tuple(float(x) for x in row) for row in successor),
            h_ref=1.0,
        )
        reference = ect_reference(provisional)
        instance = generate_due_dates(replace(provisional, h_ref=reference.makespan), cfg.seed)
        instances.append(instance)

        metadata = {
            "source_hashes": source_manifest,
            "node_json_hash": source_manifest["road:nodes"],
            "paths_json_hash": source_manifest["road:paths"],
            "config_hash": cfg.normalized_hash,
            "projection_threshold_m": snap_threshold,
            "gps_exclusion_hash": exclusion_hash,
            "coordinate_cleaning_version": cfg.coordinate_cleaning_version,
            "router_version": "edge_projection_undirected_v1",
            "router_code_hash": _sha256_file(router_code),
            "task_ids": [task.task_id for task in instance.tasks],
            "speed_kmh": cfg.speed_kmh,
        }
        cache = DailyRoutingCache(
            task_ids=tuple(metadata["task_ids"]),
            loaded_travel_min=np.asarray([task.loaded_travel_min for task in tasks]),
            initial_empty_min=initial,
            successor_empty_min=successor,
            metadata=metadata,
        )
        split_dir = cfg.processed_dir / "instances" / split.value
        split_dir.mkdir(parents=True, exist_ok=True)
        instance_path = split_dir / f"{date_value}.pkl"
        with instance_path.open("wb") as stream:
            pickle.dump(instance, stream, protocol=pickle.HIGHEST_PROTOCOL)
        save_routing_cache(split_dir / f"{date_value}.routing.npz", cache)
        instance_files.append(instance_path.relative_to(cfg.project_root).as_posix())

    normalization = _normalization(instances)
    normalization_text = json.dumps(normalization, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    (cfg.processed_dir / "normalization.json").write_text(normalization_text, encoding="utf-8")
    split_counts = {
        split.value: sum(len(instance.tasks) for instance in instances if instance.split == split)
        for split in DatasetSplit
    }
    manifest = DatasetManifest(
        raw_task_count=len(raw),
        qualified_date_count=qualified_count,
        pre_snap_valid_count=pre_snap_count,
        retained_task_count=sum(split_counts.values()),
        snap_threshold_m=snap_threshold,
        split_counts=split_counts,
        instance_files=tuple(instance_files),
    )
    (cfg.processed_dir / "dataset_manifest.json").write_text(
        json.dumps(asdict(manifest), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    after = source_hashes(cfg)
    if after != before:
        raise RuntimeError("read-only source hashes changed during dataset preparation")
    return manifest
