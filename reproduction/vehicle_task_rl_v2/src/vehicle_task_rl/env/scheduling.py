"""Deterministic append-only vehicle-task scheduling transitions."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from vehicle_task_rl.domain import DailyInstance


def _readonly_copy(value: np.ndarray) -> np.ndarray:
    copied = np.array(value, copy=True)
    copied.setflags(write=False)
    return copied


@dataclass(frozen=True, slots=True)
class SchedulingObservation:
    vehicle_available: np.ndarray
    vehicle_last_task: np.ndarray
    vehicle_workload: np.ndarray
    remaining_mask: np.ndarray
    allowed_action_pairs: np.ndarray | None = None


class VehicleTaskEnv:
    def __init__(self, balance_lambda: float = 0.05, *, reward_scale_min: float | None = None,
                 day_horizon_min: float | None = None) -> None:
        self.balance_lambda = float(balance_lambda)
        if reward_scale_min is not None and (not np.isfinite(reward_scale_min) or reward_scale_min <= 0):
            raise ValueError("reward scale must be finite and positive")
        self.reward_scale_min = reward_scale_min
        if day_horizon_min is not None and (not np.isfinite(day_horizon_min) or day_horizon_min <= 0):
            raise ValueError('day horizon must be finite positive')
        self.day_horizon_min = day_horizon_min
        self.instance: DailyInstance
        self.vehicle_available: np.ndarray
        self.vehicle_last_task: np.ndarray
        self.vehicle_workload: np.ndarray
        self.remaining_mask: np.ndarray
        self.completion_min: np.ndarray
        self.assigned_vehicle: np.ndarray
        self.empty_travel_min: np.ndarray

    def reset(self, instance: DailyInstance) -> SchedulingObservation:
        if not instance.tasks:
            raise ValueError("instance must contain at least one task")
        if instance.h_ref <= 0:
            raise ValueError("instance h_ref must be positive")
        self.instance = instance
        vehicle_count, task_count = len(instance.vehicles), len(instance.tasks)
        if len(instance.initial_empty_min) != vehicle_count:
            raise ValueError("initial_empty_min row count does not match vehicles")
        if any(len(row) != task_count for row in instance.initial_empty_min):
            raise ValueError("initial_empty_min column count does not match tasks")
        if len(instance.successor_empty_min) != task_count or any(
            len(row) != task_count for row in instance.successor_empty_min
        ):
            raise ValueError("successor_empty_min must be square by task count")
        self.vehicle_available = np.zeros(vehicle_count, dtype=np.float64)
        self.vehicle_last_task = np.full(vehicle_count, -1, dtype=np.int64)
        self.vehicle_workload = np.zeros(vehicle_count, dtype=np.float64)
        self.remaining_mask = np.ones(task_count, dtype=np.bool_)
        self.completion_min = np.full(task_count, np.nan, dtype=np.float64)
        self.assigned_vehicle = np.full(task_count, -1, dtype=np.int64)
        self.empty_travel_min = np.zeros(task_count, dtype=np.float64)
        self._allowed_cache = None
        self.guard_seconds = 0.
        self.compatible_candidate_count = 0
        self.blocked_candidate_count = 0
        if self.day_horizon_min is not None:
            from .day_guard import make_ect_certificate, replay_remaining
            started = perf_counter()
            self.day_certificate = make_ect_certificate(instance)
            if max(replay_remaining(instance, self.vehicle_available, self.vehicle_last_task,
                                    self.day_certificate)) > self.day_horizon_min:
                raise ValueError('initial ECT certificate exceeds day horizon')
            self.guard_seconds += perf_counter() - started
        if self.feasible_actions().size == 0:
            raise ValueError("instance starts without any feasible action")
        return self.observation()

    def observation(self) -> SchedulingObservation:
        return SchedulingObservation(
            vehicle_available=_readonly_copy(self.vehicle_available),
            vehicle_last_task=_readonly_copy(self.vehicle_last_task),
            vehicle_workload=_readonly_copy(self.vehicle_workload),
            remaining_mask=_readonly_copy(self.remaining_mask),
            allowed_action_pairs=(_readonly_copy(self.feasible_actions())
                                  if self.day_horizon_min is not None else None),
        )

    def feasible_actions(self) -> np.ndarray:
        if self.day_horizon_min is not None and self._allowed_cache is not None:
            return self._allowed_cache
        pairs = []
        for vehicle_index, vehicle in enumerate(self.instance.vehicles):
            for task_index, task in enumerate(self.instance.tasks):
                if not self.remaining_mask[task_index]:
                    continue
                if vehicle.category != task.required_category:
                    continue
                if vehicle.tonnage < task.minimum_tonnage:
                    continue
                pairs.append((vehicle.vehicle_id, task.task_id, vehicle_index, task_index))
        pairs.sort(key=lambda value: (value[0], value[1]))
        if self.day_horizon_min is not None:
            from .day_guard import guard_candidate
            started = perf_counter()
            self.compatible_candidate_count += len(pairs)
            allowed = [p for p in pairs if guard_candidate(
                self.instance, self.vehicle_available, self.vehicle_last_task, self.day_certificate,
                (p[2], p[3]), horizon_min=self.day_horizon_min) is not None]
            self.blocked_candidate_count += len(pairs) - len(allowed)
            self.guard_seconds += perf_counter() - started
            self._allowed_cache = np.asarray([(p[2], p[3]) for p in allowed], dtype=np.int64).reshape(-1, 2)
            self._allowed_cache.setflags(write=False)
            return self._allowed_cache
        if not pairs:
            return np.empty((0, 2), dtype=np.int64)
        return np.asarray([(item[2], item[3]) for item in pairs], dtype=np.int64)

    def _imbalance(self) -> float:
        by_category: dict[str, list[int]] = {}
        for index, vehicle in enumerate(self.instance.vehicles):
            by_category.setdefault(vehicle.category, []).append(index)
        total = 0.0
        for indices in by_category.values():
            values = self.vehicle_workload[indices]
            centered = (values - values.mean()) / self.instance.h_ref
            total += float(np.mean(centered**2))
        return total

    def _deadhead(self, vehicle_index: int, task_index: int) -> float:
        previous = int(self.vehicle_last_task[vehicle_index])
        if previous < 0:
            return float(self.instance.initial_empty_min[vehicle_index][task_index])
        return float(self.instance.successor_empty_min[previous][task_index])

    def step(
        self, action_index: int
    ) -> tuple[SchedulingObservation, float, bool, dict[str, float | int]]:
        actions = self.feasible_actions()
        if not 0 <= int(action_index) < len(actions):
            raise IndexError(
                f"action index {action_index} is invalid for {len(actions)} feasible actions"
            )
        vehicle_index, task_index = map(int, actions[int(action_index)])
        if self.day_horizon_min is not None:
            from .day_guard import guard_candidate
            started = perf_counter()
            certificate = guard_candidate(self.instance, self.vehicle_available, self.vehicle_last_task,
                                          self.day_certificate, (vehicle_index, task_index),
                                          horizon_min=self.day_horizon_min)
            self.guard_seconds += perf_counter() - started
            if certificate is None:
                raise RuntimeError('cached action no longer preserves day certificate')
            self.day_certificate = certificate
            self._allowed_cache = None
        before = self._imbalance()
        deadhead = self._deadhead(vehicle_index, task_index)
        task = self.instance.tasks[task_index]
        duration = deadhead + task.processing_min
        completion = float(self.vehicle_available[vehicle_index] + duration)
        tardiness = max(0.0, completion - task.due_min)

        self.vehicle_available[vehicle_index] = completion
        self.vehicle_last_task[vehicle_index] = task_index
        self.vehicle_workload[vehicle_index] += duration
        self.remaining_mask[task_index] = False
        self.completion_min[task_index] = completion
        self.assigned_vehicle[task_index] = vehicle_index
        self.empty_travel_min[task_index] = deadhead

        after = self._imbalance()
        scale = self.reward_scale_min or (self.instance.n_tasks * self.instance.h_ref)
        reward = -tardiness / scale
        reward -= self.balance_lambda * (after - before)
        done = not bool(self.remaining_mask.any())
        if not done and self.feasible_actions().size == 0:
            raise RuntimeError("remaining tasks exist but no feasible action is available")
        return (
            self.observation(),
            float(reward),
            done,
            {
                "vehicle_index": vehicle_index,
                "task_index": task_index,
                "deadhead_min": deadhead,
                "completion_min": completion,
                "tardiness_min": tardiness,
                "imbalance": after,
            },
        )
