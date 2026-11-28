"""Conservative remaining-schedule witness; not an optimal feasibility oracle."""
from dataclasses import dataclass
import math

import numpy as np

from vehicle_task_rl.baselines import ect_reference
from vehicle_task_rl.domain import DailyInstance

GUARD_VERSION = 'ect-residual-order-v2'


@dataclass(frozen=True)
class DayCertificate:
    vehicle_orders: tuple[tuple[int, ...], ...]


def _validate(instance, available, last, certificate):
    m, n = len(instance.vehicles), instance.n_tasks
    if len(certificate.vehicle_orders) != m or np.shape(available) != (m,) or np.shape(last) != (m,):
        raise ValueError('certificate or state shape mismatch')
    if not np.isfinite(available).all() or (np.asarray(available) < 0).any():
        raise ValueError('state must be finite and nonnegative')
    if any(int(p) != p or not -1 <= p < n for p in last):
        raise ValueError('invalid last task')
    flat = [j for queue in certificate.vehicle_orders for j in queue]
    if len(set(flat)) != len(flat) or any(type(j) is not int or not 0 <= j < n for j in flat):
        raise ValueError('invalid duplicate or out of bounds certificate orders')


def _append(instance, v, j, time, previous):
    vehicle, task = instance.vehicles[v], instance.tasks[j]
    if vehicle.category != task.required_category or vehicle.tonnage < task.minimum_tonnage:
        raise ValueError('certificate assigns incompatible vehicle')
    empty = instance.initial_empty_min[v][j] if previous < 0 else instance.successor_empty_min[previous][j]
    if not math.isfinite(empty) or empty < 0 or not math.isfinite(task.processing_min) or task.processing_min < 0:
        raise ValueError('certificate route and processing must be finite nonnegative')
    return float(time + empty + task.processing_min)


def make_ect_certificate(instance: DailyInstance) -> DayCertificate:
    schedule = ect_reference(instance)
    queues = [[] for _ in instance.vehicles]
    for v, j in schedule.assignments:
        queues[v].append(j)
    result = DayCertificate(tuple(tuple(q) for q in queues))
    replay_remaining(instance, np.zeros(len(queues)), np.full(len(queues), -1), result)
    return result


def replay_remaining(instance: DailyInstance, available: np.ndarray, last: np.ndarray,
                     certificate: DayCertificate) -> tuple[float, ...]:
    _validate(instance, available, last, certificate)
    finish = []
    for v, queue in enumerate(certificate.vehicle_orders):
        time, previous = float(available[v]), int(last[v])
        for j in queue:
            time = _append(instance, v, j, time, previous)
            previous = j
        finish.append(time)
    return tuple(finish)


def guard_candidate(instance: DailyInstance, available: np.ndarray, last: np.ndarray,
                    certificate: DayCertificate, pair: tuple[int, int], *,
                    horizon_min: float) -> DayCertificate | None:
    _validate(instance, available, last, certificate)
    if not math.isfinite(horizon_min) or horizon_min <= 0:
        raise ValueError('horizon must be finite positive')
    v, j = map(int, pair)
    if not 0 <= v < len(instance.vehicles) or not any(j in q for q in certificate.vehicle_orders):
        return None
    vehicle, task = instance.vehicles[v], instance.tasks[j]
    if vehicle.category != task.required_category or vehicle.tonnage < task.minimum_tonnage:
        return None
    times, previous = np.array(available, copy=True), np.array(last, copy=True)
    times[v] = _append(instance, v, j, times[v], int(previous[v]))
    if times[v] > horizon_min:
        return None
    previous[v] = j
    changed = DayCertificate(tuple(tuple(k for k in q if k != j) for q in certificate.vehicle_orders))
    if any(time > horizon_min for time in replay_remaining(instance, times, previous, changed)):
        return None
    return changed
