"""Deterministic reference policies used for H_ref and sanity evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vehicle_task_rl.domain import DailyInstance


@dataclass(frozen=True, slots=True)
class ScheduleResult:
    assignments: tuple[tuple[int, int], ...]
    completion_min: tuple[float, ...]
    workload_min: tuple[float, ...]
    makespan: float


def ect_reference(instance: DailyInstance) -> ScheduleResult:
    """Append the feasible pair with earliest completion, then stable IDs."""

    vehicle_count, task_count = len(instance.vehicles), len(instance.tasks)
    available = np.zeros(vehicle_count, dtype=np.float64)
    workload = np.zeros(vehicle_count, dtype=np.float64)
    last = np.full(vehicle_count, -1, dtype=np.int64)
    remaining = set(range(task_count))
    completion = np.zeros(task_count, dtype=np.float64)
    assignments: list[tuple[int, int]] = []
    while remaining:
        candidates = []
        for vehicle_index, vehicle in enumerate(instance.vehicles):
            for task_index in remaining:
                task = instance.tasks[task_index]
                if vehicle.category != task.required_category or vehicle.tonnage < task.minimum_tonnage:
                    continue
                previous = int(last[vehicle_index])
                empty = (
                    instance.initial_empty_min[vehicle_index][task_index]
                    if previous < 0
                    else instance.successor_empty_min[previous][task_index]
                )
                finish = available[vehicle_index] + empty + task.processing_min
                candidates.append(
                    (
                        float(finish),
                        vehicle.vehicle_id,
                        task.task_id,
                        vehicle_index,
                        task_index,
                        float(empty),
                    )
                )
        if not candidates:
            raise ValueError("ECT found remaining tasks without a compatible action")
        finish, _, _, vehicle_index, task_index, empty = min(candidates)
        available[vehicle_index] = finish
        workload[vehicle_index] += empty + instance.tasks[task_index].processing_min
        last[vehicle_index] = task_index
        completion[task_index] = finish
        remaining.remove(task_index)
        assignments.append((vehicle_index, task_index))
    return ScheduleResult(
        assignments=tuple(assignments),
        completion_min=tuple(float(value) for value in completion),
        workload_min=tuple(float(value) for value in workload),
        makespan=float(completion.max(initial=0.0)),
    )
