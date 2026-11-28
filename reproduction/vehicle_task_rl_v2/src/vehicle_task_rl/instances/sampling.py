"""Deterministic stratified training subinstances."""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace

from vehicle_task_rl.baselines import ect_reference
from vehicle_task_rl.domain import DailyInstance
from vehicle_task_rl.instances.due_dates import generate_due_dates


def _rank(seed: int, task_id: str) -> int:
    return int.from_bytes(
        hashlib.sha256(f"{seed}|{task_id}".encode("utf-8")).digest()[:8], "big"
    )


def sample_training_instance(
    instance: DailyInstance, size: int, seed: int
) -> DailyInstance:
    if size <= 0:
        raise ValueError("sample size must be positive")
    if size >= instance.n_tasks:
        return instance
    groups: dict[tuple[str, str, float], list[int]] = {}
    for index, task in enumerate(instance.tasks):
        key = (task.task_type, task.required_category, task.minimum_tonnage)
        groups.setdefault(key, []).append(index)
    exact = {key: size * len(indices) / instance.n_tasks for key, indices in groups.items()}
    allocated = {key: min(len(groups[key]), math.floor(value)) for key, value in exact.items()}
    remaining = size - sum(allocated.values())
    order = sorted(
        groups,
        key=lambda key: (-(exact[key] - math.floor(exact[key])), str(key)),
    )
    while remaining:
        progressed = False
        for key in order:
            if allocated[key] < len(groups[key]):
                allocated[key] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            raise RuntimeError("could not allocate requested stratified sample")
    selected = []
    for key, indices in groups.items():
        ranked = sorted(indices, key=lambda index: (_rank(seed, instance.tasks[index].task_id), index))
        selected.extend(ranked[: allocated[key]])
    selected.sort()
    tasks = tuple(instance.tasks[index] for index in selected)
    initial = tuple(
        tuple(instance.initial_empty_min[vehicle][index] for index in selected)
        for vehicle in range(len(instance.vehicles))
    )
    successor = tuple(
        tuple(instance.successor_empty_min[source][target] for target in selected)
        for source in selected
    )
    provisional = DailyInstance(
        instance_id=f"{instance.instance_id}:n{size}:s{seed}",
        split=instance.split,
        vehicles=instance.vehicles,
        tasks=tasks,
        initial_empty_min=initial,
        successor_empty_min=successor,
        h_ref=1.0,
    )
    h_ref = ect_reference(provisional).makespan
    return generate_due_dates(replace(provisional, h_ref=h_ref), seed)
