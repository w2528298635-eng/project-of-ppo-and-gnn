"""Replay teacher states and train the actor with supervised action labels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from vehicle_task_rl.domain import DailyInstance
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import (
    FeatureSchema, StateGraph, batch_state_graphs, build_state_graph, build_state_graph_template,
)
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from vehicle_task_rl.training.teachers import TeacherSchedule, pair_action_index


@dataclass(frozen=True, slots=True)
class ImitationExample:
    graph: StateGraph
    action_index: int


def teacher_examples(instance: DailyInstance, teacher: TeacherSchedule, schema: FeatureSchema,
                     *, top_k: int, action_time_features: bool,
                     selected_steps: set[int] | None = None,
                     env_factory: Callable[[], VehicleTaskEnv] | None = None) -> list[ImitationExample]:
    if len(teacher.action_pairs) != instance.n_tasks:
        raise ValueError("teacher must be a complete schedule")
    env = VehicleTaskEnv() if env_factory is None else env_factory()
    observation = env.reset(instance)
    template = build_state_graph_template(instance, schema)
    examples = []
    for step, pair in enumerate(teacher.action_pairs):
        action_index = pair_action_index(env, pair)
        if selected_steps is None or step in selected_steps:
            graph = build_state_graph(instance, observation, schema, top_k,
                                      template=template, action_time_features=action_time_features)
            examples.append(ImitationExample(graph, action_index))
        observation, _, _, _ = env.step(action_index)
    return examples


def train_imitation_epoch(model: HeteroActorCritic, optimizer: torch.optim.Optimizer,
                          examples: list[ImitationExample], *, minibatch_size: int,
                          max_grad_norm: float = 0.5) -> dict[str, float]:
    if not examples or minibatch_size <= 0:
        raise ValueError("imitation requires examples and a positive minibatch size")
    model.train()
    device = next(model.parameters()).device
    order = torch.randperm(len(examples)).tolist()
    loss_total, correct, count = 0.0, 0, 0
    for start in range(0, len(order), minibatch_size):
        selected = [examples[index] for index in order[start:start + minibatch_size]]
        graph = batch_state_graphs([item.graph for item in selected]).to(device)
        logits, _ = model(graph)
        losses = []
        offset = 0
        for item in selected:
            size = len(item.graph.action_pairs)
            local = logits[offset:offset + size]
            losses.append(torch.logsumexp(local, dim=0) - local[item.action_index])
            correct += int(local.argmax().item() == item.action_index)
            offset += size
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite imitation loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError("non-finite imitation gradient")
        optimizer.step()
        loss_total += float(loss.detach()) * len(selected)
        count += len(selected)
    return {"imitation_loss": loss_total / count, "teacher_action_accuracy": correct / count,
            "imitation_examples": count}
