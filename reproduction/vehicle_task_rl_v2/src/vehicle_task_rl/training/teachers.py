"""Feasible full-day teachers and strictly improving complete schedules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from vehicle_task_rl.domain import DailyInstance
from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.env.scheduling import VehicleTaskEnv


@dataclass(frozen=True, slots=True)
class TeacherSchedule:
    action_pairs: tuple[tuple[int, int], ...]
    total_tardiness: float
    final_imbalance: float
    total_empty_travel: float
    rule: str = "model"

    @property
    def rank(self) -> tuple[float, float, float]:
        return self.total_tardiness, self.final_imbalance, self.total_empty_travel

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_pairs": [list(pair) for pair in self.action_pairs],
            "total_tardiness": self.total_tardiness,
            "final_imbalance": self.final_imbalance,
            "total_empty_travel": self.total_empty_travel,
            "rule": self.rule,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TeacherSchedule":
        values = [float(data[key]) for key in ("total_tardiness", "final_imbalance", "total_empty_travel")]
        if not np.isfinite(values).all() or any(value < 0 for value in values):
            raise ValueError("teacher metrics must be finite and non-negative")
        return cls(tuple(tuple(map(int, pair)) for pair in data["action_pairs"]),
                   *values, rule=str(data.get("rule", "model")))


def schedule_from_env(env: VehicleTaskEnv, pairs: list[tuple[int, int]], rule: str) -> TeacherSchedule:
    metrics = compute_metrics(env)
    return TeacherSchedule(tuple(pairs), metrics.total_tardiness,
                           metrics.final_imbalance, metrics.total_empty_travel, rule)


def pair_action_index(env: VehicleTaskEnv, pair: tuple[int, int]) -> int:
    matches = np.flatnonzero(np.all(env.feasible_actions() == np.asarray(pair), axis=1))
    if len(matches) != 1:
        raise ValueError(f"teacher action {pair} must assign each order once and remain feasible")
    return int(matches[0])


def replay_schedule(instance: DailyInstance, pairs: tuple[tuple[int, int], ...],
                    rule: str = "replay", *,
                    env_factory: Callable[[], VehicleTaskEnv] | None = None) -> TeacherSchedule:
    if len(pairs) != instance.n_tasks or sorted(task for _, task in pairs) != list(range(instance.n_tasks)):
        raise ValueError("a complete schedule must assign every order exactly once")
    env = VehicleTaskEnv() if env_factory is None else env_factory()
    env.reset(instance)
    for pair in pairs:
        env.step(pair_action_index(env, pair))
    return schedule_from_env(env, list(pairs), rule)


def dispatch_schedule(instance: DailyInstance, rule: str, *,
                      env_factory: Callable[[], VehicleTaskEnv] | None = None) -> TeacherSchedule:
    if rule not in {"ect", "edd", "min_slack"}:
        raise ValueError(f"unknown dispatch rule {rule!r}")
    env = VehicleTaskEnv() if env_factory is None else env_factory()
    env.reset(instance)
    pairs = []
    while env.remaining_mask.any():
        actions = env.feasible_actions()
        best_by_task = {}
        for index, (vehicle_index, task_index) in enumerate(actions):
            vehicle_index, task_index = int(vehicle_index), int(task_index)
            finish = (env.vehicle_available[vehicle_index] + env._deadhead(vehicle_index, task_index)
                      + instance.tasks[task_index].processing_min)
            key = (float(finish), instance.vehicles[vehicle_index].vehicle_id)
            if task_index not in best_by_task or key < best_by_task[task_index][0]:
                best_by_task[task_index] = (key, index)
        choices = []
        for task_index, ((finish, vehicle_id), action_index) in best_by_task.items():
            task = instance.tasks[task_index]
            primary = finish if rule == "ect" else (task.due_min if rule == "edd" else task.due_min - finish)
            # Select urgency using the earliest feasible vehicle, never a deliberately late one.
            key = (primary, vehicle_id, task.task_id) if rule == "ect" else (primary, finish, task.task_id, vehicle_id)
            choices.append((key, action_index))
        selected = min(choices)[1]
        pair = tuple(map(int, actions[selected]))
        env.step(selected)
        pairs.append(pair)
    return schedule_from_env(env, pairs, rule)


def build_teacher_pool(instances: list[DailyInstance]) -> dict[str, TeacherSchedule]:
    pool = {}
    for instance in instances:
        if instance.instance_id in pool:
            raise ValueError(f"duplicate instance id {instance.instance_id}")
        pool[instance.instance_id] = min(
            (dispatch_schedule(instance, rule) for rule in ("ect", "edd", "min_slack")),
            key=lambda schedule: schedule.rank,
        )
    return pool


def update_teacher(incumbent: TeacherSchedule, candidate: TeacherSchedule) -> TeacherSchedule:
    return candidate if candidate.rank < incumbent.rank else incumbent
