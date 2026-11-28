"""Native-PyTorch relation-specific message passing."""

from __future__ import annotations

import torch
from torch import nn

from vehicle_task_rl.graph.state_graph import StateGraph


def _aggregate(messages: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    output = messages.new_zeros((size, messages.shape[-1]))
    if messages.shape[0] == 0:
        return output
    output.index_add_(0, index, messages)
    degree = messages.new_zeros((size, 1))
    degree.index_add_(0, index, messages.new_ones((messages.shape[0], 1)))
    return output / degree.clamp_min(1.0)


class RelationalLayer(nn.Module):
    def __init__(self, hidden_size: int, edge_size: int = 1, successor_edge_size: int = 1) -> None:
        super().__init__()
        self.vehicle_to_task = nn.Sequential(
            nn.Linear(hidden_size + edge_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, hidden_size)
        )
        self.task_to_vehicle = nn.Sequential(
            nn.Linear(hidden_size + edge_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, hidden_size)
        )
        self.task_to_task = nn.Sequential(
            nn.Linear(hidden_size + successor_edge_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, hidden_size)
        )
        self.vehicle_update = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size), nn.ReLU(), nn.Linear(hidden_size, hidden_size)
        )
        self.task_update = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size), nn.ReLU(), nn.Linear(hidden_size, hidden_size)
        )
        self.vehicle_norm = nn.LayerNorm(hidden_size)
        self.task_norm = nn.LayerNorm(hidden_size)

    def forward(
        self, vehicle_h: torch.Tensor, task_h: torch.Tensor, graph: StateGraph
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vehicle_index, task_index = graph.candidate_index
        vehicle_messages = self.task_to_vehicle(
            torch.cat((task_h[task_index], graph.candidate_attr), dim=-1)
        )
        vehicle_aggregate = _aggregate(vehicle_messages, vehicle_index, vehicle_h.shape[0])
        task_messages = self.vehicle_to_task(
            torch.cat((vehicle_h[vehicle_index], graph.candidate_attr), dim=-1)
        )
        task_from_vehicle = _aggregate(task_messages, task_index, task_h.shape[0])

        source, destination = graph.successor_index
        successor_messages = self.task_to_task(
            torch.cat((task_h[destination], graph.successor_attr), dim=-1)
        )
        # The semantic edge remains O_i -> O_j ("j can follow i"), while
        # information flows from the possible successor O_j back to O_i.
        # This lets the actor judge a current order using the quality of its
        # likely continuation without introducing a second, reverse edge.
        task_from_task = _aggregate(successor_messages, source, task_h.shape[0])
        vehicle_delta = self.vehicle_update(torch.cat((vehicle_h, vehicle_aggregate), dim=-1))
        task_delta = self.task_update(
            torch.cat((task_h, task_from_vehicle, task_from_task), dim=-1)
        )
        return (
            self.vehicle_norm(vehicle_h + vehicle_delta),
            self.task_norm(task_h + task_delta),
        )
