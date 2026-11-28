from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.data.raw import (
    load_active_vehicles,
    load_raw_tasks,
    parse_tonnage,
    select_active_vehicles,
    source_hashes,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("25t", 25.0), ("50T", 50.0), ("2T双排", 2.0), ("1.495T", 1.495)],
)
def test_parse_tonnage_normalizes_real_values(raw: object, expected: float) -> None:
    assert parse_tonnage(raw) == expected


@pytest.mark.parametrize("raw", [None, "UNKNOWN", "", float("nan"), -2])
def test_parse_tonnage_rejects_missing_or_invalid_values(raw: object) -> None:
    assert parse_tonnage(raw) is None


def test_select_active_vehicles_uses_three_way_intersection_and_stable_parking() -> None:
    fleet = pd.DataFrame(
        {
            "车辆编号*": ["V3", "V1", "V2", "V4"],
            "车辆类型*": ["叉车", "叉车", "货车", "货车"],
            "规格*": ["5T", "2T双排", "8t", "bad"],
        }
    )
    history = pd.DataFrame({"车辆编号": ["V1", "V2", "V3", "V4"]})
    binding = pd.DataFrame({0: ["V1", "V2", "V3", "V4"]})

    vehicles = select_active_vehicles(
        fleet,
        history,
        binding,
        parking_assignment={"V1": "C"},
    )

    assert [vehicle.vehicle_id for vehicle in vehicles] == ["V1", "V2", "V3"]
    assert [vehicle.tonnage for vehicle in vehicles] == [2.0, 8.0, 5.0]
    assert vehicles[0].parking_label == "C"
    assert {vehicle.parking_label for vehicle in vehicles} <= {"A", "B", "C"}


def _real_config_or_skip() -> ExperimentConfig:
    config_path = Path(__file__).parents[2] / "configs" / "base.yaml"
    cfg = ExperimentConfig.load(config_path)
    required = [*cfg.excel_files.values(), cfg.node_json, cfg.paths_json]
    if not all(path.exists() for path in required):
        pytest.skip("local read-only Waigaoqiao sources are unavailable")
    return cfg


@pytest.mark.integration
def test_real_sources_match_audited_contract_and_remain_unchanged() -> None:
    cfg = _real_config_or_skip()
    before = source_hashes(cfg)

    tasks = load_raw_tasks(cfg)
    vehicles = load_active_vehicles(cfg)

    after = source_hashes(cfg)
    assert len(tasks) == 5535
    assert len(vehicles) == 58
    assert set(tasks["工单类型"].dropna()) == {"厂内闪送", "仓库配送", "装卸施工"}
    assert before == after


@pytest.mark.integration
def test_real_source_manifest_is_json_serializable() -> None:
    manifest = source_hashes(_real_config_or_skip())
    assert json.loads(json.dumps(manifest, sort_keys=True)) == manifest
