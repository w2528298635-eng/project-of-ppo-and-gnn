"""Build a compact vehicle/task graph from an immutable environment snapshot."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch

from vehicle_task_rl.domain import DailyInstance
from vehicle_task_rl.env.scheduling import SchedulingObservation


@dataclass(frozen=True, slots=True)
class FeatureSchema:
    vehicle_categories: tuple[str, ...]
    task_types: tuple[str, ...]
    continuous_mean: Mapping[str, float]
    continuous_std: Mapping[str, float]

    def normalize(self, name: str, value: float) -> float:
        mean = float(self.continuous_mean.get(name, 0.0))
        std = max(float(self.continuous_std.get(name, 1.0)), 1e-8)
        return (float(value) - mean) / std


@dataclass(frozen=True, slots=True)
class StateGraph:
    vehicle_x: torch.Tensor
    task_x: torch.Tensor
    candidate_index: torch.Tensor
    candidate_attr: torch.Tensor
    successor_index: torch.Tensor
    successor_attr: torch.Tensor
    vehicle_batch: torch.Tensor
    task_batch: torch.Tensor
    action_batch: torch.Tensor
    num_graphs: int
    action_pairs: np.ndarray
    vehicle_ids: tuple[str, ...]
    task_ids: tuple[str, ...]

    def to(self, device: torch.device | str) -> "StateGraph":
        return StateGraph(
            vehicle_x=self.vehicle_x.to(device),
            task_x=self.task_x.to(device),
            candidate_index=self.candidate_index.to(device),
            candidate_attr=self.candidate_attr.to(device),
            successor_index=self.successor_index.to(device),
            successor_attr=self.successor_attr.to(device),
            vehicle_batch=self.vehicle_batch.to(device),
            task_batch=self.task_batch.to(device),
            action_batch=self.action_batch.to(device),
            num_graphs=self.num_graphs,
            action_pairs=self.action_pairs,
            vehicle_ids=self.vehicle_ids,
            task_ids=self.task_ids,
        )


@dataclass(frozen=True, slots=True)
class StateGraphTemplate:
    """Static per-instance graph data reused across all decision states."""

    instance_id: str
    task_count: int
    task_x: torch.Tensor
    successor_order: tuple[tuple[int, ...], ...]


def _one_hot(value: str, vocabulary: tuple[str, ...], label: str) -> list[float]:
    if value not in vocabulary:
        raise ValueError(f"unknown {label} {value!r}")
    return [1.0 if item == value else 0.0 for item in vocabulary]


def _compatible_pair(instance: DailyInstance, first: int, second: int) -> bool:
    task_a, task_b = instance.tasks[first], instance.tasks[second]
    return any(
        vehicle.category == task_a.required_category == task_b.required_category
        and vehicle.tonnage >= max(task_a.minimum_tonnage, task_b.minimum_tonnage)
        for vehicle in instance.vehicles
    )


def _task_feature_rows(instance: DailyInstance, schema: FeatureSchema) -> list[list[float]]:
    rows = []
    for task in instance.tasks:
        rows.append(
            _one_hot(task.task_type, schema.task_types, "task type")
            + _one_hot(task.required_category, schema.vehicle_categories, "required category")
            + [
                schema.normalize("minimum_tonnage", task.minimum_tonnage),
                schema.normalize("longitude", task.origin_lon),
                schema.normalize("latitude", task.origin_lat),
                schema.normalize("longitude", task.destination_lon),
                schema.normalize("latitude", task.destination_lat),
                schema.normalize("load_min", task.load_min),
                schema.normalize("loaded_travel_min", task.loaded_travel_min),
                schema.normalize("unload_min", task.unload_min),
                schema.normalize("due_min", task.due_min),
            ]
        )
    return rows


def build_state_graph_template(
    instance: DailyInstance,
    schema: FeatureSchema,
) -> StateGraphTemplate:
    """Precompute task features and globally sorted compatible successors."""

    successor_order = []
    for source in range(instance.n_tasks):
        candidates = [
            target
            for target in range(instance.n_tasks)
            if target != source and _compatible_pair(instance, source, target)
        ]
        candidates.sort(
            key=lambda target: (
                instance.successor_empty_min[source][target],
                instance.tasks[target].task_id,
            )
        )
        successor_order.append(tuple(candidates))
    return StateGraphTemplate(
        instance_id=instance.instance_id,
        task_count=instance.n_tasks,
        task_x=torch.tensor(_task_feature_rows(instance, schema), dtype=torch.float32),
        successor_order=tuple(successor_order),
    )


def build_state_graph(
    instance: DailyInstance,
    observation: SchedulingObservation,
    schema: FeatureSchema,
    top_k: int = 5,
    *,
    template: StateGraphTemplate | None = None,
    action_time_features: bool = False,
) -> StateGraph:
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    remaining = np.flatnonzero(observation.remaining_mask).tolist()
    local_task = {original: local for local, original in enumerate(remaining)}
    if template is not None and (
        template.instance_id != instance.instance_id or template.task_count != instance.n_tasks
    ):
        raise ValueError("state graph template does not match the instance")

    vehicle_rows = []
    for index, vehicle in enumerate(instance.vehicles):
        last = int(observation.vehicle_last_task[index])
        if last < 0:
            lon, lat = vehicle.initial_lon, vehicle.initial_lat
        else:
            lon = instance.tasks[last].destination_lon
            lat = instance.tasks[last].destination_lat
        vehicle_rows.append(
            _one_hot(vehicle.category, schema.vehicle_categories, "vehicle category")
            + [
                schema.normalize("vehicle_tonnage", vehicle.tonnage),
                schema.normalize("vehicle_available", observation.vehicle_available[index]),
                schema.normalize("longitude", lon),
                schema.normalize("latitude", lat),
                schema.normalize("vehicle_workload", observation.vehicle_workload[index]),
            ]
        )

    task_x = (
        template.task_x[remaining]
        if template is not None
        else torch.tensor(_task_feature_rows(instance, schema), dtype=torch.float32)[remaining]
    )

    actions = []
    for vehicle_index, vehicle in enumerate(instance.vehicles):
        previous = int(observation.vehicle_last_task[vehicle_index])
        for task_index in remaining:
            task = instance.tasks[task_index]
            if vehicle.category != task.required_category or vehicle.tonnage < task.minimum_tonnage:
                continue
            deadhead = (
                instance.initial_empty_min[vehicle_index][task_index]
                if previous < 0
                else instance.successor_empty_min[previous][task_index]
            )
            actions.append(
                (vehicle.vehicle_id, task.task_id, vehicle_index, task_index, float(deadhead))
            )
    actions.sort(key=lambda item: (item[0], item[1]))
    if observation.allowed_action_pairs is not None:
        allowed = {tuple(map(int, p)) for p in observation.allowed_action_pairs}
        actions = [item for item in actions if (item[2], item[3]) in allowed]
        actual = np.asarray([(item[2], item[3]) for item in actions], dtype=np.int64).reshape(-1, 2)
        if not np.array_equal(actual, observation.allowed_action_pairs):
            raise ValueError('allowed actions do not match sorted compatible remaining pairs')
    action_pairs = np.asarray([(item[2], item[3]) for item in actions], dtype=np.int64).reshape(-1, 2)
    action_pairs.setflags(write=False)
    candidate_index = torch.tensor(
        [[item[2] for item in actions], [local_task[item[3]] for item in actions]],
        dtype=torch.long,
    )
    candidate_rows = []
    for _, _, vehicle_index, task_index, deadhead in actions:
        row = [schema.normalize("empty_travel_min", deadhead)]
        if action_time_features:
            task = instance.tasks[task_index]
            finish = float(observation.vehicle_available[vehicle_index]) + deadhead + task.processing_min
            # A signed interval has zero origin: do not subtract the mean due date.
            slack_scale = max(float(schema.continuous_std.get("due_min", 1.0)), 1e-8)
            row.extend((schema.normalize("vehicle_available", finish), (task.due_min - finish) / slack_scale))
        candidate_rows.append(row)
    candidate_attr = torch.tensor(candidate_rows, dtype=torch.float32).reshape(
        -1, 3 if action_time_features else 1
    )

    successors = []
    for source in remaining:
        if template is None:
            candidates = [
                target
                for target in remaining
                if target != source and _compatible_pair(instance, source, target)
            ]
            candidates.sort(
                key=lambda target: (
                    instance.successor_empty_min[source][target],
                    instance.tasks[target].task_id,
                )
            )
            selected = candidates[:top_k]
        else:
            selected = []
            if top_k > 0:
                for target in template.successor_order[source]:
                    if observation.remaining_mask[target]:
                        selected.append(target)
                        if len(selected) == top_k:
                            break
        for target in selected:
            successors.append(
                (source, target, float(instance.successor_empty_min[source][target]))
            )
    successor_index = torch.tensor(
        [
            [local_task[item[0]] for item in successors],
            [local_task[item[1]] for item in successors],
        ],
        dtype=torch.long,
    )
    if not successors:
        successor_index = torch.empty((2, 0), dtype=torch.long)
    successor_attr = torch.tensor(
        [[schema.normalize("empty_travel_min", item[2])] for item in successors],
        dtype=torch.float32,
    ).reshape(-1, 1)

    return StateGraph(
        vehicle_x=torch.tensor(vehicle_rows, dtype=torch.float32),
        task_x=task_x,
        candidate_index=candidate_index,
        candidate_attr=candidate_attr,
        successor_index=successor_index,
        successor_attr=successor_attr,
        vehicle_batch=torch.zeros(len(instance.vehicles), dtype=torch.long),
        task_batch=torch.zeros(len(remaining), dtype=torch.long),
        action_batch=torch.zeros(len(actions), dtype=torch.long),
        num_graphs=1,
        action_pairs=action_pairs,
        vehicle_ids=tuple(vehicle.vehicle_id for vehicle in instance.vehicles),
        task_ids=tuple(instance.tasks[index].task_id for index in remaining),
    )


def batch_state_graphs(graphs: list[StateGraph]) -> StateGraph:
    if not graphs:
        raise ValueError("cannot batch zero state graphs")
    vehicle_x, task_x, candidate_attr, successor_attr = [], [], [], []
    candidate_indices, successor_indices = [], []
    vehicle_batch, task_batch, action_batch = [], [], []
    action_pairs, vehicle_ids, task_ids = [], [], []
    vehicle_offset = 0
    task_offset = 0
    for graph_index, graph in enumerate(graphs):
        if graph.num_graphs != 1:
            raise ValueError("nested graph batches are not supported")
        vehicle_x.append(graph.vehicle_x)
        task_x.append(graph.task_x)
        candidate_indices.append(
            graph.candidate_index
            + torch.tensor([[vehicle_offset], [task_offset]], dtype=torch.long)
        )
        successor_indices.append(graph.successor_index + task_offset)
        candidate_attr.append(graph.candidate_attr)
        successor_attr.append(graph.successor_attr)
        vehicle_batch.append(torch.full((graph.vehicle_x.shape[0],), graph_index, dtype=torch.long))
        task_batch.append(torch.full((graph.task_x.shape[0],), graph_index, dtype=torch.long))
        action_batch.append(
            torch.full((graph.candidate_index.shape[1],), graph_index, dtype=torch.long)
        )
        action_pairs.append(graph.action_pairs)
        vehicle_ids.extend(graph.vehicle_ids)
        task_ids.extend(graph.task_ids)
        vehicle_offset += graph.vehicle_x.shape[0]
        task_offset += graph.task_x.shape[0]
    pairs = np.concatenate(action_pairs, axis=0)
    pairs.setflags(write=False)
    return StateGraph(
        vehicle_x=torch.cat(vehicle_x, dim=0),
        task_x=torch.cat(task_x, dim=0),
        candidate_index=torch.cat(candidate_indices, dim=1),
        candidate_attr=torch.cat(candidate_attr, dim=0),
        successor_index=torch.cat(successor_indices, dim=1),
        successor_attr=torch.cat(successor_attr, dim=0),
        vehicle_batch=torch.cat(vehicle_batch),
        task_batch=torch.cat(task_batch),
        action_batch=torch.cat(action_batch),
        num_graphs=len(graphs),
        action_pairs=pairs,
        vehicle_ids=tuple(vehicle_ids),
        task_ids=tuple(task_ids),
    )
