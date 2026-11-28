"""Edge-level Actor and graph-level Critic."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Categorical

from vehicle_task_rl.graph.state_graph import StateGraph
from vehicle_task_rl.models.relational import RelationalLayer


def _mean_by_batch(values: torch.Tensor, batch: torch.Tensor, count: int) -> torch.Tensor:
    output = values.new_zeros((count, values.shape[-1]))
    output.index_add_(0, batch, values)
    sizes = values.new_zeros((count, 1))
    sizes.index_add_(0, batch, values.new_ones((values.shape[0], 1)))
    return output / sizes.clamp_min(1.0)


@dataclass(frozen=True, slots=True)
class PolicyOutput:
    action_index: int
    action_pair: tuple[int, int]
    log_prob: torch.Tensor
    entropy: torch.Tensor
    value: torch.Tensor


class HeteroActorCritic(nn.Module):
    def __init__(
        self,
        vehicle_feature_size: int,
        task_feature_size: int,
        hidden_size: int = 128,
        message_passing_layers: int = 2,
        candidate_feature_size: int = 1,
    ) -> None:
        super().__init__()
        self.candidate_feature_size = candidate_feature_size
        self.vehicle_encoder = nn.Sequential(
            nn.Linear(vehicle_feature_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, hidden_size)
        )
        self.task_encoder = nn.Sequential(
            nn.Linear(task_feature_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, hidden_size)
        )
        self.layers = nn.ModuleList(
            RelationalLayer(hidden_size, edge_size=candidate_feature_size) for _ in range(message_passing_layers)
        )
        self.edge_encoder = nn.Sequential(nn.Linear(candidate_feature_size, hidden_size), nn.ReLU())
        self.actor = nn.Sequential(
            nn.Linear(hidden_size * 5, hidden_size), nn.ReLU(), nn.Linear(hidden_size, 1)
        )
        self.critic = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size), nn.ReLU(), nn.Linear(hidden_size, 1)
        )

    def encode(self, graph: StateGraph) -> tuple[torch.Tensor, torch.Tensor]:
        vehicle_h = self.vehicle_encoder(graph.vehicle_x)
        task_h = self.task_encoder(graph.task_x)
        for layer in self.layers:
            vehicle_h, task_h = layer(vehicle_h, task_h, graph)
        return vehicle_h, task_h

    def forward(self, graph: StateGraph) -> tuple[torch.Tensor, torch.Tensor]:
        if graph.candidate_index.shape[1] == 0:
            raise ValueError("actor requires at least one feasible action")
        vehicle_h, task_h = self.encode(graph)
        global_vehicle = _mean_by_batch(vehicle_h, graph.vehicle_batch, graph.num_graphs)
        global_task = _mean_by_batch(task_h, graph.task_batch, graph.num_graphs)
        vehicle_index, task_index = graph.candidate_index
        edge_h = self.edge_encoder(graph.candidate_attr)
        action_graph = graph.action_batch
        actor_input = torch.cat(
            (
                vehicle_h[vehicle_index],
                task_h[task_index],
                edge_h,
                global_vehicle[action_graph],
                global_task[action_graph],
            ),
            dim=-1,
        )
        logits = self.actor(actor_input).squeeze(-1)
        value = self.critic(torch.cat((global_vehicle, global_task), dim=-1)).squeeze(-1)
        if graph.num_graphs == 1:
            value = value.squeeze(0)
        return logits, value

    def act(self, graph: StateGraph, deterministic: bool = False) -> PolicyOutput:
        if graph.num_graphs != 1:
            raise ValueError("act expects a single state graph")
        logits, value = self(graph)
        distribution = Categorical(logits=logits)
        action = torch.argmax(logits) if deterministic else distribution.sample()
        index = int(action.item())
        pair = tuple(int(value) for value in graph.action_pairs[index])
        return PolicyOutput(
            action_index=index,
            action_pair=pair,
            log_prob=distribution.log_prob(action),
            entropy=distribution.entropy(),
            value=value,
        )
