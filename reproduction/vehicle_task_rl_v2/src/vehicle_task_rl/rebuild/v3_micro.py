"""Deterministic tiny-day contrast bank and exact representation labels."""

from dataclasses import dataclass, replace
import math

import numpy as np

from vehicle_task_rl.domain import DailyInstance
from vehicle_task_rl.env.scheduling import SchedulingObservation, VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import StateGraph, build_state_graph
from vehicle_task_rl.rebuild.v3_graph import V3GraphSchema, V3StateGraph, build_v3_state_graph
from vehicle_task_rl.rebuild.v3_oracle import TinyExactOracle


@dataclass(frozen=True, slots=True)
class ExactLabel:
    instance_id: str
    observation: SchedulingObservation
    optimal_pairs: tuple[tuple[int, int], ...]
    optimal_indices: tuple[int, ...]
    exact_remaining_tardiness: float
    old: StateGraph
    v3: V3StateGraph
    is_initial: bool
    is_counterexample: bool


def variant_days(bank: tuple[DailyInstance, ...]) -> tuple[DailyInstance, ...]:
    """Four frozen contrast mechanisms, with count represented by two days."""
    if not bank or bank[0].n_tasks != 4:
        raise ValueError("counterexamples require the frozen four-task case")
    base = bank[0]
    first_two = base.tasks[:2]
    small = replace(base, instance_id="v3c-count-two", tasks=first_two,
                    initial_empty_min=tuple(tuple(row[:2]) for row in base.initial_empty_min),
                    successor_empty_min=tuple(tuple(row[:2]) for row in
                                              base.successor_empty_min[:2]), h_ref=720.)
    duplicated = tuple(replace(task, task_id=f"{task.task_id}-copy",
                               work_order_id=f"{task.work_order_id}-copy")
                       for task in first_two)
    pattern = (0, 1, 0, 1)
    large = replace(base, instance_id="v3c-count-four", tasks=first_two + duplicated,
                    initial_empty_min=tuple(tuple(row[i] for i in pattern)
                                            for row in base.initial_empty_min),
                    successor_empty_min=tuple(tuple(
                        0.0 if i == j else base.successor_empty_min[pattern[i]][pattern[j]]
                        for j in range(4)) for i in range(4)), h_ref=720.)
    urgent_tasks = list(base.tasks)
    urgent_tasks[3] = replace(urgent_tasks[3], due_min=5.)
    far_initial = tuple(tuple(35.0 if j == 3 else value
                              for j, value in enumerate(row))
                        for row in base.initial_empty_min)
    far = replace(base, instance_id="v3c-far-urgent", tasks=tuple(urgent_tasks),
                  initial_empty_min=far_initial, h_ref=720.)
    eligible = [i for i, vehicle in enumerate(base.vehicles)
                if vehicle.category == first_two[0].required_category and
                vehicle.tonnage >= first_two[0].minimum_tonnage]
    if len(eligible) != 2:
        raise ValueError("scarcity contrast requires two initially eligible vehicles")
    vehicles = list(base.vehicles)
    high_index = eligible[1]
    vehicles[high_index] = replace(vehicles[high_index], tonnage=10.)
    scarce_tasks = list(base.tasks)
    scarce_tasks[0] = replace(scarce_tasks[0], minimum_tonnage=10., due_min=20.)
    scarce = replace(base, instance_id="v3c-scarce-ten-ton", vehicles=tuple(vehicles),
                     tasks=tuple(scarce_tasks), h_ref=720.)
    task_order = (2, 0, 3, 1)
    vehicle_order = list(range(len(base.vehicles)))
    vehicle_order[eligible[0]], vehicle_order[eligible[1]] = (
        vehicle_order[eligible[1]], vehicle_order[eligible[0]])
    permuted = replace(
        base, instance_id="v3c-equivariant-permutation", h_ref=720.,
        vehicles=tuple(base.vehicles[i] for i in vehicle_order),
        tasks=tuple(base.tasks[i] for i in task_order),
        initial_empty_min=tuple(tuple(base.initial_empty_min[v][t] for t in task_order)
                                for v in vehicle_order),
        successor_empty_min=tuple(tuple(base.successor_empty_min[i][j]
                                        for j in task_order) for i in task_order))
    return small, large, far, scarce, permuted


def _state_key(observation: SchedulingObservation):
    return (tuple(bool(x) for x in observation.remaining_mask),
            tuple(float(x) for x in observation.vehicle_available),
            tuple(int(x) for x in observation.vehicle_last_task))


def collect_exact_labels(days: tuple[DailyInstance, ...], schema: V3GraphSchema):
    """Label optimal and one off-optimal branch per day without model sampling."""
    if len({day.instance_id for day in days}) != len(days):
        raise ValueError("duplicate micro case identity")
    labels = []
    initial_values = {}
    route_values = {}
    for day in days:
        oracle = TinyExactOracle(day)
        seen = set()
        for branch in (False, True):
            env = VehicleTaskEnv(balance_lambda=0, reward_scale_min=720,
                                 day_horizon_min=None)
            observation = env.reset(day)
            reward_sum = 0.0
            diverged = False
            for step in range(day.n_tasks):
                value, optimal = oracle.optimal_actions(observation)
                actions = env.feasible_actions()
                pairs = tuple(tuple(map(int, pair)) for pair in actions)
                optimal_indices = tuple(i for i, pair in enumerate(pairs) if pair in optimal)
                if not optimal_indices:
                    raise ValueError("exact label is not a physical environment action")
                if step == 0:
                    initial_values[day.instance_id] = value
                key = _state_key(observation)
                if key not in seen:
                    old = build_state_graph(day, observation, schema.base,
                                            top_k=day.n_tasks, action_time_features=True)
                    v3 = build_v3_state_graph(day, observation, schema)
                    if (not np.array_equal(old.action_pairs, actions) or
                            not np.array_equal(v3.base.action_pairs, actions)):
                        raise ValueError("micro graph action order differs from environment")
                    labels.append(ExactLabel(day.instance_id, observation, optimal,
                                             optimal_indices, value, old, v3,
                                             step == 0, day.instance_id.startswith("v3c-")))
                    seen.add(key)
                action = optimal_indices[0]
                if branch and not diverged:
                    alternatives = [i for i in range(len(pairs)) if i not in optimal_indices]
                    if not alternatives:
                        break
                    action = alternatives[0]
                    diverged = True
                observation, reward, done, _ = env.step(action)
                reward_sum += reward
            if not branch:
                if not done or not math.isclose(-reward_sum * 720.,
                                                initial_values[day.instance_id], abs_tol=1e-7):
                    raise ValueError("exact micro path disagrees with environment reward")
                route_values[day.instance_id] = -reward_sum * 720.
    return tuple(labels), {"case_count": len(days), "label_count": len(labels),
                           "initial_exact_tardiness": initial_values,
                           "main_optimal_path_tardiness": route_values,
                           "certificate_used": False, "model_used": False}
