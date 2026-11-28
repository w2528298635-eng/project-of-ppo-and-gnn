"""Deterministic, read-only adapters for the legacy Excel sources."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Mapping

import pandas as pd

from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.domain import Vehicle


_TONNAGE = re.compile(r"(?<![0-9.])([0-9]+(?:\.[0-9]+)?)\s*[tT吨]")


def parse_tonnage(value: object) -> float | None:
    """Parse positive tonnage from real values such as ``2T双排``."""

    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) and number > 0 else None
    match = _TONNAGE.search(str(value).strip())
    if not match:
        return None
    number = float(match.group(1))
    return number if math.isfinite(number) and number > 0 else None


def _clean_id(value: object) -> str:
    return str(value).strip()


def _fallback_parking(
    vehicle_ids: list[str], known: Mapping[str, str]
) -> dict[str, str]:
    assignment = {
        vehicle_id: str(label).strip().upper()
        for vehicle_id, label in known.items()
        if str(label).strip().upper() in {"A", "B", "C"}
    }
    counts = {
        label: sum(assignment.get(vehicle_id) == label for vehicle_id in vehicle_ids)
        for label in "ABC"
    }
    for vehicle_id in vehicle_ids:
        if vehicle_id in assignment:
            continue
        label = min("ABC", key=lambda item: (counts[item], item))
        assignment[vehicle_id] = label
        counts[label] += 1
    return assignment


def select_active_vehicles(
    fleet: pd.DataFrame,
    history: pd.DataFrame,
    binding: pd.DataFrame,
    parking_assignment: Mapping[str, str],
) -> tuple[Vehicle, ...]:
    """Select the sorted master/history/binding intersection without mutations."""

    required_fleet = {"车辆编号*", "车辆类型*", "规格*"}
    required_history = {"车辆编号"}
    if not required_fleet <= set(fleet.columns):
        raise ValueError(f"fleet is missing columns {sorted(required_fleet - set(fleet.columns))}")
    if not required_history <= set(history.columns):
        raise ValueError("history is missing column 车辆编号")
    if binding.shape[1] < 1:
        raise ValueError("binding must contain a vehicle-ID column")

    history_ids = {_clean_id(value) for value in history["车辆编号"].dropna()}
    binding_ids = {_clean_id(value) for value in binding.iloc[:, 0].dropna()}
    rows: dict[str, tuple[str, float]] = {}
    for _, row in fleet.iterrows():
        if pd.isna(row["车辆编号*"]) or pd.isna(row["车辆类型*"]):
            continue
        vehicle_id = _clean_id(row["车辆编号*"])
        tonnage = parse_tonnage(row["规格*"])
        if tonnage is None:
            continue
        rows[vehicle_id] = (str(row["车辆类型*"]).strip(), tonnage)

    active_ids = sorted(set(rows) & history_ids & binding_ids)
    parking = _fallback_parking(active_ids, parking_assignment)
    return tuple(
        Vehicle(
            vehicle_id=vehicle_id,
            category=rows[vehicle_id][0],
            tonnage=rows[vehicle_id][1],
            parking_label=parking[vehicle_id],
        )
        for vehicle_id in active_ids
    )


def load_raw_tasks(cfg: ExperimentConfig) -> pd.DataFrame:
    """Load a defensive copy of the 5,535-row historical task table."""

    path = cfg.excel_files.get("historical_tasks")
    if path is None:
        raise ValueError("paths.excel_files.historical_tasks is required")
    frame = pd.read_excel(path, sheet_name="运输任务", engine="openpyxl")
    required = {
        "任务编号",
        "工单编号",
        "工单类型",
        "车辆编号",
        "车辆类型",
        "车辆规格",
        "实际起点",
        "实际终点",
        "实际开始",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"historical task workbook is missing columns {sorted(missing)}")
    return frame.copy(deep=True)


def _load_parking_assignment(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    assignment = value.get("assignment", {}) if isinstance(value, dict) else {}
    if not isinstance(assignment, dict):
        raise ValueError("vehicle_parking.json assignment must be an object")
    return {str(key).strip(): str(label).strip() for key, label in assignment.items()}


def load_active_vehicles(cfg: ExperimentConfig) -> tuple[Vehicle, ...]:
    fleet_path = cfg.excel_files.get("fleet")
    binding_path = cfg.excel_files.get("driver_vehicle")
    if fleet_path is None or binding_path is None:
        raise ValueError("fleet and driver_vehicle Excel paths are required")
    fleet = pd.read_excel(fleet_path, sheet_name="车辆列表", engine="openpyxl")
    history = load_raw_tasks(cfg)
    binding = pd.read_excel(
        binding_path, sheet_name="司机对应车辆", header=None, engine="openpyxl"
    )
    return select_active_vehicles(
        fleet, history, binding, _load_parking_assignment(cfg.vehicle_parking_json)
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_paths(cfg: ExperimentConfig) -> dict[str, Path]:
    paths = {f"excel:{name}": path for name, path in cfg.excel_files.items()}
    paths.update(
        {
            "road:nodes": cfg.node_json,
            "road:paths": cfg.paths_json,
            "legacy:vehicle_parking": cfg.vehicle_parking_json,
        }
    )
    return dict(sorted(paths.items()))


def source_hashes(cfg: ExperimentConfig) -> dict[str, str]:
    """Hash every configured read-only input; missing files fail loudly."""

    result: dict[str, str] = {}
    for name, path in source_paths(cfg).items():
        if not path.is_file():
            raise FileNotFoundError(f"read-only source is missing: {path}")
        result[name] = _sha256(path)
    return result
