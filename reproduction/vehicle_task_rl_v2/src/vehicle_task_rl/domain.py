"""Immutable records shared by data, environment, graph, and training code."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum


class DatasetSplit(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


@dataclass(frozen=True, slots=True)
class Vehicle:
    vehicle_id: str
    category: str
    tonnage: float
    parking_label: str
    initial_lon: float = 0.0
    initial_lat: float = 0.0


@dataclass(frozen=True, slots=True)
class RawTask:
    task_id: str
    work_order_id: str
    task_type: str
    required_category: str
    minimum_tonnage: float
    origin_lon: float
    origin_lat: float
    destination_lon: float
    destination_lat: float
    source_date: date


@dataclass(frozen=True, slots=True)
class Task:
    task_id: str
    work_order_id: str
    task_type: str
    required_category: str
    minimum_tonnage: float
    origin_lon: float
    origin_lat: float
    destination_lon: float
    destination_lat: float
    load_min: float
    loaded_travel_min: float
    unload_min: float
    due_min: float = 0.0
    earliest_completion_min: float = 0.0
    urgency: str = ""

    @property
    def processing_min(self) -> float:
        return self.load_min + self.loaded_travel_min + self.unload_min


@dataclass(frozen=True, slots=True)
class DailyInstance:
    instance_id: str
    split: DatasetSplit
    vehicles: tuple[Vehicle, ...]
    tasks: tuple[Task, ...]
    initial_empty_min: tuple[tuple[float, ...], ...]
    successor_empty_min: tuple[tuple[float, ...], ...]
    h_ref: float

    @property
    def n_tasks(self) -> int:
        return len(self.tasks)
