"""Full-support V3 graph with explicit counts, competition and time pressure."""

from dataclasses import dataclass, replace

import numpy as np
import torch

from vehicle_task_rl.graph.state_graph import (
    FeatureSchema, StateGraph, StateGraphTemplate, build_state_graph,
    build_state_graph_template, batch_state_graphs,
)


@dataclass(frozen=True, slots=True)
class V3GraphSchema:
    base: FeatureSchema
    tonnage_levels: tuple[float, ...]

    def __post_init__(self):
        if (not self.base.vehicle_categories or not self.base.task_types or
                not self.tonnage_levels or
                tuple(sorted(set(self.tonnage_levels))) != self.tonnage_levels):
            raise ValueError("V3 categorical and tonnage schema must be frozen")

    @property
    def context_size(self):
        return 2 + len(self.base.vehicle_categories) * (9 + 3 * len(self.tonnage_levels))


@dataclass(frozen=True, slots=True)
class V3StateGraph:
    base: StateGraph
    context: torch.Tensor

    def to(self, device: torch.device | str):
        return V3StateGraph(self.base.to(device), self.context.to(device))


def _context(instance, observation, schema: V3GraphSchema) -> torch.Tensor:
    remaining = [task for index, task in enumerate(instance.tasks)
                 if observation.remaining_mask[index]]
    horizon = float(instance.h_ref)
    if horizon <= 0:
        raise ValueError("invalid horizon")
    values = [len(remaining) / 100.0, 1.0 - len(remaining) / instance.n_tasks]
    for category in schema.base.vehicle_categories:
        tasks = [task for task in remaining if task.required_category == category]
        vehicles = [(index, vehicle) for index, vehicle in enumerate(instance.vehicles)
                    if vehicle.category == category]
        workload = sum(task.processing_min for task in tasks)
        capacity = sum(max(0.0, horizon - observation.vehicle_available[index])
                       for index, _vehicle in vehicles)
        due_half = sum(task.processing_min for task in tasks
                       if task.due_min <= 0.5 * horizon)
        due_three_quarters = sum(task.processing_min for task in tasks
                                 if task.due_min <= 0.75 * horizon)
        capacity_half = sum(max(0.0, 0.5 * horizon - observation.vehicle_available[index])
                            for index, _vehicle in vehicles)
        capacity_three_quarters = sum(
            max(0.0, 0.75 * horizon - observation.vehicle_available[index])
            for index, _vehicle in vehicles)
        values.extend((len(tasks) / 100.0, workload / horizon,
                       len(vehicles) / 16.0, capacity / (16.0 * horizon),
                       (workload - capacity) / horizon,
                       due_half / horizon, due_three_quarters / horizon,
                       (due_half - capacity_half) / horizon,
                       (due_three_quarters - capacity_three_quarters) / horizon))
        for level in schema.tonnage_levels:
            scarce = [task for task in tasks if task.minimum_tonnage >= level]
            capable = [(index, vehicle) for index, vehicle in vehicles
                       if vehicle.tonnage >= level]
            demand = sum(task.processing_min for task in scarce)
            available = sum(max(0.0, horizon - observation.vehicle_available[index])
                            for index, _vehicle in capable)
            values.extend((len(scarce) / 100.0, demand / horizon,
                           (demand - available) / horizon))
    if len(values) != schema.context_size or not np.isfinite(values).all():
        raise ValueError("V3 context size or values invalid")
    return torch.tensor([values], dtype=torch.float32)


def build_v3_state_graph(instance, observation, schema: V3GraphSchema,
                         *, template: StateGraphTemplate | None = None) -> V3StateGraph:
    """Use every physical vehicle-task action and all compatible successors."""
    graph = build_state_graph(instance, observation, schema.base,
                              top_k=instance.n_tasks, template=template,
                              action_time_features=True)
    remaining = np.flatnonzero(observation.remaining_mask).tolist()
    compatible = [sum(vehicle.category == task.required_category and
                      vehicle.tonnage >= task.minimum_tonnage
                      for vehicle in instance.vehicles)
                  for task in instance.tasks]
    action_rows = []
    for vehicle_index, task_index in graph.action_pairs:
        vehicle_index, task_index = int(vehicle_index), int(task_index)
        task = instance.tasks[task_index]
        previous = int(observation.vehicle_last_task[vehicle_index])
        deadhead = (instance.initial_empty_min[vehicle_index][task_index] if previous < 0
                    else instance.successor_empty_min[previous][task_index])
        finish = observation.vehicle_available[vehicle_index] + deadhead + task.processing_min
        opportunity = sum(
            other != task_index and instance.tasks[other].due_min < task.due_min and
            instance.vehicles[vehicle_index].category == instance.tasks[other].required_category and
            instance.vehicles[vehicle_index].tonnage >= instance.tasks[other].minimum_tonnage
            for other in remaining)
        action_rows.append((max(0.0, finish - task.due_min) / instance.h_ref,
                            compatible[task_index] / 16.0, opportunity / 100.0))
    candidate_extra = torch.tensor(action_rows, dtype=torch.float32).reshape(-1, 3)
    successor_rows = []
    for local_first, local_second in graph.successor_index.T.tolist():
        first, second = instance.tasks[remaining[local_first]], instance.tasks[remaining[local_second]]
        shared = sum(vehicle.category == first.required_category == second.required_category and
                     vehicle.tonnage >= max(first.minimum_tonnage, second.minimum_tonnage)
                     for vehicle in instance.vehicles)
        successor_rows.append(((second.due_min - first.due_min) / instance.h_ref,
                               first.processing_min / instance.h_ref,
                               second.processing_min / instance.h_ref,
                               shared / 16.0))
    successor_extra = torch.tensor(successor_rows, dtype=torch.float32).reshape(-1, 4)
    base = replace(graph, candidate_attr=torch.cat((graph.candidate_attr, candidate_extra), dim=1),
                   successor_attr=torch.cat((graph.successor_attr, successor_extra), dim=1))
    context = _context(instance, observation, schema)
    if not torch.isfinite(base.candidate_attr).all() or not torch.isfinite(base.successor_attr).all():
        raise ValueError("nonfinite V3 edge features")
    return V3StateGraph(base, context)


def batch_v3_state_graphs(graphs: list[V3StateGraph]) -> V3StateGraph:
    if not graphs:
        raise ValueError("cannot batch zero V3 graphs")
    return V3StateGraph(batch_state_graphs([graph.base for graph in graphs]),
                        torch.cat([graph.context for graph in graphs], dim=0))


__all__ = ["V3GraphSchema", "V3StateGraph", "build_v3_state_graph",
           "batch_v3_state_graphs", "build_state_graph_template"]
