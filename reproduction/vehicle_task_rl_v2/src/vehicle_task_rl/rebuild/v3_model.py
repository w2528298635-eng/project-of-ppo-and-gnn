"""V3 relation-attention Actor/Critic with explicit sum/count channels."""

import math

import torch
from torch import nn

from vehicle_task_rl.rebuild.v3_graph import V3StateGraph


def _pool(nodes: torch.Tensor, batch: torch.Tensor, count: int) -> torch.Tensor:
    sums = nodes.new_zeros((count, nodes.shape[-1]))
    sums.index_add_(0, batch, nodes)
    sizes = nodes.new_zeros((count, 1))
    sizes.index_add_(0, batch, nodes.new_ones((len(batch), 1)))
    return torch.cat((sums / sizes.clamp_min(1), sums / 100.0,
                      torch.log1p(sizes)), dim=-1)


class RelationAttention(nn.Module):
    """Aggregate a directed relation without losing multiplicity information."""

    def __init__(self, hidden: int, edge_features: int):
        super().__init__()
        self.source = nn.Linear(hidden, hidden)
        self.edge = nn.Linear(edge_features, hidden)
        self.query = nn.Linear(hidden, hidden)

    def forward(self, source_h, target_h, source_index, target_index, edge_attr):
        size, hidden = target_h.shape
        if target_index.numel() == 0:
            return target_h.new_zeros((size, hidden * 2 + 1))
        messages = torch.tanh(self.source(source_h[source_index]) + self.edge(edge_attr))
        scores = (messages * self.query(target_h[target_index])).sum(-1) / math.sqrt(hidden)
        maximum = scores.new_full((size,), -torch.inf).scatter_reduce(
            0, target_index, scores, reduce="amax", include_self=True)
        exp = torch.exp(scores - maximum[target_index])
        divisor = scores.new_zeros((size,)).index_add(0, target_index, exp)
        weighted = messages * (exp / divisor[target_index].clamp_min(1e-12))[:, None]
        attentive = messages.new_zeros((size, hidden)).index_add(0, target_index, weighted)
        sums = messages.new_zeros((size, hidden)).index_add(0, target_index, messages)
        counts = messages.new_zeros((size, 1)).index_add(
            0, target_index, messages.new_ones((len(target_index), 1)))
        return torch.cat((attentive, sums / counts.clamp_min(1).sqrt(),
                          torch.log1p(counts)), dim=-1)


class V3Layer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.task_to_vehicle = RelationAttention(hidden, 6)
        self.vehicle_to_task = RelationAttention(hidden, 6)
        self.successor_to_task = RelationAttention(hidden, 5)
        self.predecessor_to_task = RelationAttention(hidden, 5)
        self.vehicle_update = nn.Sequential(nn.Linear(hidden * 3 + 1, hidden),
                                            nn.ReLU(), nn.Linear(hidden, hidden))
        self.task_update = nn.Sequential(nn.Linear(hidden * 7 + 3, hidden),
                                         nn.ReLU(), nn.Linear(hidden, hidden))
        self.vehicle_norm = nn.LayerNorm(hidden)
        self.task_norm = nn.LayerNorm(hidden)

    def forward(self, vehicle_h, task_h, graph):
        vehicle, task = graph.candidate_index
        task_to_vehicle = self.task_to_vehicle(
            task_h, vehicle_h, task, vehicle, graph.candidate_attr)
        vehicle_to_task = self.vehicle_to_task(
            vehicle_h, task_h, vehicle, task, graph.candidate_attr)
        source, destination = graph.successor_index
        successor = self.successor_to_task(
            task_h, task_h, destination, source, graph.successor_attr)
        predecessor = self.predecessor_to_task(
            task_h, task_h, source, destination, graph.successor_attr)
        vehicle_next = self.vehicle_norm(vehicle_h + self.vehicle_update(
            torch.cat((vehicle_h, task_to_vehicle), dim=-1)))
        task_next = self.task_norm(task_h + self.task_update(
            torch.cat((task_h, vehicle_to_task, successor, predecessor), dim=-1)))
        return vehicle_next, task_next


class V3ActorCritic(nn.Module):
    def __init__(self, vehicle_features: int, task_features: int,
                 context_features: int, *, hidden_size: int = 128, layers: int = 2):
        super().__init__()
        if layers <= 0 or hidden_size <= 0:
            raise ValueError("V3 model width and layers must be positive")
        self.vehicle_encoder = nn.Sequential(nn.Linear(vehicle_features, hidden_size),
                                             nn.ReLU(), nn.Linear(hidden_size, hidden_size))
        self.task_encoder = nn.Sequential(nn.Linear(task_features, hidden_size),
                                          nn.ReLU(), nn.Linear(hidden_size, hidden_size))
        self.context_encoder = nn.Sequential(nn.Linear(context_features, hidden_size),
                                             nn.ReLU(), nn.Linear(hidden_size, hidden_size))
        self.layers = nn.ModuleList(V3Layer(hidden_size) for _ in range(layers))
        self.edge_encoder = nn.Sequential(nn.Linear(6, hidden_size), nn.ReLU())
        self.actor = nn.Sequential(nn.Linear(hidden_size * 8 + 2, hidden_size),
                                   nn.ReLU(), nn.Linear(hidden_size, 1))
        self.critic = nn.Sequential(nn.Linear(hidden_size * 5 + 2, hidden_size),
                                    nn.ReLU(), nn.Linear(hidden_size, 1))

    def forward_components(self, graph: V3StateGraph):
        """Return legacy policy/value outputs plus per-action hidden features."""
        base = graph.base
        if base.candidate_index.shape[1] == 0:
            raise ValueError("V3 actor requires at least one legal action")
        vehicle_h = self.vehicle_encoder(base.vehicle_x)
        task_h = self.task_encoder(base.task_x)
        context_h = self.context_encoder(graph.context)
        for layer in self.layers:
            vehicle_h, task_h = layer(vehicle_h, task_h, base)
        global_vehicle = _pool(vehicle_h, base.vehicle_batch, base.num_graphs)
        global_task = _pool(task_h, base.task_batch, base.num_graphs)
        vehicle, task = base.candidate_index
        action_graph = base.action_batch
        action_input = torch.cat((vehicle_h[vehicle], task_h[task],
                                  self.edge_encoder(base.candidate_attr),
                                  global_vehicle[action_graph], global_task[action_graph],
                                  context_h[action_graph]), dim=-1)
        logits = self.actor(action_input).squeeze(-1)
        value = self.critic(torch.cat((global_vehicle, global_task,
                                       context_h), dim=-1)).squeeze(-1)
        state_value = value.squeeze(0) if base.num_graphs == 1 else value
        return logits, state_value, action_input

    def forward(self, graph: V3StateGraph):
        logits, state_value, _action_features = self.forward_components(graph)
        return logits, state_value
