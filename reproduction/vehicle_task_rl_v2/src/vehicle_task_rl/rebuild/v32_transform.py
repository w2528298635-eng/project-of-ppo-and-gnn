"""Score-blind capacity and deadline stress transformation for V3.2 days."""

from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import math

from vehicle_task_rl.domain import DailyInstance


TRANSFORM_VERSION = "capacity_deadline_v1"
PROMOTION_FRACTIONS = {"叉车": 0.15, "货车": 0.15, "牵引车": 0.08}
URGENT_SLACK_RANGES = {
    "regular": (25.0, 70.0),
    "urgent": (15.0, 60.0),
    "high_load": (25.0, 70.0),
}


def _rank(seed: int, identity: str, kind: str, item_id: str) -> bytes:
    payload = f"{seed}:{identity}:{kind}:{item_id}".encode("utf-8")
    return hashlib.sha256(payload).digest()


def _due(earliest: float, processing: float, slack: float, horizon: float) -> float:
    value = max(earliest + 5.0, earliest + slack + 0.5 * processing)
    return min(horizon, math.ceil(value / 5.0) * 5.0)


def transform_day(day: DailyInstance, *, scenario: str, seed: int,
                  new_instance_id: str | None = None,
                  intensity: float = 1.0) -> tuple[DailyInstance, dict]:
    """Create one deterministic day variant without consulting any schedule score.

    The recipe removes at most one redundant top-capacity forklift, promotes a
    fixed score-blind fraction of eligible orders in each vehicle category to
    that category's available top tonnage, and makes promoted orders urgent.
    Route matrices and service durations are preserved.
    """
    if (scenario not in URGENT_SLACK_RANGES or type(seed) is not int or
            not math.isfinite(float(intensity)) or not 0.0 <= intensity <= 1.0):
        raise ValueError("unknown V3.2 scenario or invalid seed")
    identity = new_instance_id or day.instance_id
    if not identity or day.h_ref <= 0 or not day.vehicles or not day.tasks:
        raise ValueError("cannot transform an empty or invalid day")
    if len(day.initial_empty_min) != len(day.vehicles) or any(
            len(row) != len(day.tasks) for row in day.initial_empty_min):
        raise ValueError("initial route matrix shape differs from day")

    by_category = defaultdict(list)
    for index, vehicle in enumerate(day.vehicles):
        by_category[vehicle.category].append((index, vehicle))

    removed_vehicle_ids = []
    removed_indices = set()
    forklifts = by_category.get("叉车", [])
    if intensity >= 0.75 and len(forklifts) >= 5:
        top_tonnage = max(vehicle.tonnage for _index, vehicle in forklifts)
        top = [(index, vehicle) for index, vehicle in forklifts
               if vehicle.tonnage == top_tonnage]
        if len(top) >= 2:
            index, vehicle = min(top, key=lambda pair: _rank(
                seed, identity, "remove_forklift", pair[1].vehicle_id))
            removed_indices.add(index)
            removed_vehicle_ids.append(vehicle.vehicle_id)

    kept_indices = [index for index in range(len(day.vehicles))
                    if index not in removed_indices]
    vehicles = tuple(day.vehicles[index] for index in kept_indices)
    initial = tuple(day.initial_empty_min[index] for index in kept_indices)
    capacities = {}
    for vehicle in vehicles:
        capacities[vehicle.category] = max(
            capacities.get(vehicle.category, float("-inf")), vehicle.tonnage)

    eligible = defaultdict(list)
    for index, task in enumerate(day.tasks):
        top = capacities.get(task.required_category)
        if top is None or not any(
                vehicle.category == task.required_category and
                vehicle.tonnage >= task.minimum_tonnage for vehicle in vehicles):
            raise ValueError("existing task loses all compatible vehicles")
        if task.minimum_tonnage < top:
            eligible[task.required_category].append((index, task))

    promoted_indices = set()
    for category, rows in eligible.items():
        fraction = PROMOTION_FRACTIONS.get(category, 0.0) * intensity
        count = min(len(rows), int(math.floor(len(rows) * fraction + 0.5)))
        if intensity > 0.0 and len(rows) >= 4:
            count = max(1, count)
        ranked = sorted(rows, key=lambda pair: (
            _rank(seed, identity, f"promote:{category}", pair[1].task_id),
            pair[1].task_id))
        promoted_indices.update(index for index, _task in ranked[:count])

    lower, upper = URGENT_SLACK_RANGES[scenario]
    tasks = []
    promoted_task_ids = []
    promoted_counts = Counter()
    for index, old_task in enumerate(day.tasks):
        category_top = capacities[old_task.required_category]
        required = category_top if index in promoted_indices else old_task.minimum_tonnage
        candidates = [(vehicle_index, vehicle) for vehicle_index, vehicle in
                      zip(kept_indices, vehicles)
                      if vehicle.category == old_task.required_category and
                      vehicle.tonnage >= required]
        if not candidates:
            raise ValueError("promoted task loses all compatible vehicles")
        earliest = min(day.initial_empty_min[vehicle_index][index]
                       for vehicle_index, _vehicle in candidates) + old_task.processing_min
        old_slack = max(5.0, old_task.due_min - old_task.earliest_completion_min -
                        0.5 * old_task.processing_min)
        if index in promoted_indices:
            digest = _rank(seed, identity, "urgent_slack", old_task.task_id)
            unit = int.from_bytes(digest[:8], "big") / (2**64 - 1)
            slack = min(old_slack, lower + unit * (upper - lower))
            urgency = "urgent"
            promoted_counts[old_task.required_category] += 1
        else:
            slack = old_slack
            urgency = old_task.urgency
        task_id = (f"{identity}-order-{index:04d}" if new_instance_id else
                   old_task.task_id)
        work_order_id = (f"{identity}-work-{index:04d}" if new_instance_id else
                         old_task.work_order_id)
        if index in promoted_indices:
            promoted_task_ids.append(task_id)
        tasks.append(replace(old_task, task_id=task_id,
                             work_order_id=work_order_id,
                             minimum_tonnage=required,
                             earliest_completion_min=earliest,
                             due_min=_due(earliest, old_task.processing_min,
                                          slack, day.h_ref),
                             urgency=urgency))

    new_day = replace(day, instance_id=identity, vehicles=vehicles,
                      tasks=tuple(tasks), initial_empty_min=initial)
    audit = {
        "transform_version": TRANSFORM_VERSION,
        "scenario": scenario,
        "seed": seed,
        "intensity": intensity,
        "removed_vehicle_ids": removed_vehicle_ids,
        "promoted_by_category": dict(sorted(promoted_counts.items())),
        "promoted_task_ids": promoted_task_ids,
        "promotion_fractions": dict(PROMOTION_FRACTIONS),
        "urgent_slack_range_min": [lower, upper],
        "processing_durations_preserved": True,
        "route_matrices_preserved": True,
    }
    return new_day, audit
