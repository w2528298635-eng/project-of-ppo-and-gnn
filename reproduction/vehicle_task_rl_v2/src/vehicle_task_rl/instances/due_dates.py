"""Reproducible urgency strata and soft due-date generation."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import replace

from vehicle_task_rl.domain import DailyInstance, Task


_ALPHA_RANGES = {
    "urgent": (0.10, 0.35),
    "normal": (0.70, 1.00),
    "relaxed": (1.05, 1.30),
}


def _hash_int(*values: object) -> int:
    payload = "|".join(map(str, values)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _uniform(seed: int, instance_id: str, task_id: str, label: str) -> float:
    integer = _hash_int(seed, instance_id, task_id, label, "alpha")
    unit = integer / float(2**64 - 1)
    low, high = _ALPHA_RANGES[label]
    return low + unit * (high - low)


def _compatible(vehicle_category: str, vehicle_tonnage: float, task: Task) -> bool:
    return vehicle_category == task.required_category and vehicle_tonnage >= task.minimum_tonnage


def _counts(size: int) -> tuple[int, int, int]:
    urgent = round(size * 0.20)
    normal = round(size * 0.60)
    relaxed = size - urgent - normal
    return urgent, normal, relaxed


def generate_due_dates(instance: DailyInstance, seed: int) -> DailyInstance:
    if instance.h_ref <= 0:
        raise ValueError("h_ref must be positive before due-date generation")
    if len(instance.initial_empty_min) != len(instance.vehicles):
        raise ValueError("initial empty-time rows must match vehicles")

    earliest: list[float] = []
    for task_index, task in enumerate(instance.tasks):
        candidates = [
            instance.initial_empty_min[vehicle_index][task_index] + task.processing_min
            for vehicle_index, vehicle in enumerate(instance.vehicles)
            if _compatible(vehicle.category, vehicle.tonnage, task)
        ]
        if not candidates:
            raise ValueError(f"task {task.task_id} has no compatible vehicle")
        earliest.append(min(candidates))

    groups: dict[tuple[str, float], list[int]] = defaultdict(list)
    for index, task in enumerate(instance.tasks):
        groups[(task.required_category, task.minimum_tonnage)].append(index)

    labels: dict[int, str] = {}
    for group_key, indices in sorted(groups.items()):
        ordered = sorted(
            indices,
            key=lambda index: (
                _hash_int(seed, instance.instance_id, instance.tasks[index].task_id, group_key),
                instance.tasks[index].task_id,
            ),
        )
        urgent_count, normal_count, _ = _counts(len(ordered))
        for position, index in enumerate(ordered):
            if position < urgent_count:
                labels[index] = "urgent"
            elif position < urgent_count + normal_count:
                labels[index] = "normal"
            else:
                labels[index] = "relaxed"

    generated = []
    for index, task in enumerate(instance.tasks):
        label = labels[index]
        alpha = _uniform(seed, instance.instance_id, task.task_id, label)
        raw_due = earliest[index] + alpha * max(0.0, instance.h_ref - earliest[index])
        due = math.ceil(raw_due / 5.0) * 5.0
        generated.append(
            replace(
                task,
                earliest_completion_min=earliest[index],
                due_min=max(due, earliest[index]),
                urgency=label,
            )
        )
    return replace(instance, tasks=tuple(generated))
