from __future__ import annotations

import numpy as np
import torch
from torch import nn

from vehicle_task_rl.graph.state_graph import StateGraph
from vehicle_task_rl.models.relational import RelationalLayer


class _TakeNodeVector(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value[:, : self.hidden_size]


class _TakeTaskRelationAggregate(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value[:, 2 * self.hidden_size : 3 * self.hidden_size]


def _one_successor_graph() -> StateGraph:
    return StateGraph(
        vehicle_x=torch.zeros((1, 1)),
        task_x=torch.zeros((2, 1)),
        candidate_index=torch.empty((2, 0), dtype=torch.long),
        candidate_attr=torch.empty((0, 1)),
        successor_index=torch.tensor([[0], [1]], dtype=torch.long),
        successor_attr=torch.tensor([[5.0]]),
        vehicle_batch=torch.zeros(1, dtype=torch.long),
        task_batch=torch.zeros(2, dtype=torch.long),
        action_batch=torch.empty(0, dtype=torch.long),
        num_graphs=1,
        action_pairs=np.empty((0, 2), dtype=np.int64),
        vehicle_ids=("V0",),
        task_ids=("O0", "O1"),
    )


def test_semantic_successor_sends_information_back_to_current_task() -> None:
    """For O0 -> O1, O0 must see O1 when scoring O0 as the current choice."""

    hidden_size = 3
    layer = RelationalLayer(hidden_size)
    layer.task_to_task = _TakeNodeVector(hidden_size)
    layer.task_update = _TakeTaskRelationAggregate(hidden_size)
    layer.task_norm = nn.Identity()
    task_h = torch.tensor([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    vehicle_h = torch.zeros((1, hidden_size))

    _, updated = layer(vehicle_h, task_h, _one_successor_graph())

    torch.testing.assert_close(updated[0], task_h[0] + task_h[1])
    torch.testing.assert_close(updated[1], task_h[1])
