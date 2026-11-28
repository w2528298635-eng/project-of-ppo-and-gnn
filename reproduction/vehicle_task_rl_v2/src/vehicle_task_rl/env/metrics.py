"""Episode-level scheduling metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vehicle_task_rl.env.scheduling import VehicleTaskEnv


@dataclass(frozen=True, slots=True)
class ScheduleMetrics:
    total_tardiness: float
    average_tardiness: float
    maximum_tardiness: float
    on_time_rate: float
    tardy_task_count: int
    makespan: float
    total_empty_travel: float
    final_imbalance: float


def compute_metrics(env: VehicleTaskEnv) -> ScheduleMetrics:
    if env.remaining_mask.any():
        raise ValueError("metrics require a completed episode")
    due = np.asarray([task.due_min for task in env.instance.tasks], dtype=np.float64)
    tardiness = np.maximum(0.0, env.completion_min - due)
    return ScheduleMetrics(
        total_tardiness=float(tardiness.sum()),
        average_tardiness=float(tardiness.mean()),
        maximum_tardiness=float(tardiness.max(initial=0.0)),
        on_time_rate=float(np.mean(tardiness == 0.0)),
        tardy_task_count=int(np.count_nonzero(tardiness > 0.0)),
        makespan=float(env.completion_min.max(initial=0.0)),
        total_empty_travel=float(env.empty_travel_min.sum()),
        final_imbalance=env._imbalance(),
    )
