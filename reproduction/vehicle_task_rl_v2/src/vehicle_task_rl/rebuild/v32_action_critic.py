"""An action-value head over the V3 Actor/Critic's legal-action features."""

from __future__ import annotations

import torch
from torch import nn

from vehicle_task_rl.rebuild.v3_graph import V3StateGraph
from vehicle_task_rl.rebuild.v3_model import V3ActorCritic


class V32ActionCritic(nn.Module):
    """V3.2 policy/state value with a detached per-legal-action Q head.

    The shared GNN and actor remain the original V3.2 model.  Q is trained on
    detached action features so its auxiliary regression cannot change the
    Actor/GNN representation; ordinary ``forward`` remains inference-compatible
    and does not compute action values.
    """

    def __init__(self, backbone: V3ActorCritic):
        super().__init__()
        if not isinstance(backbone, V3ActorCritic):
            raise TypeError("backbone must be V3ActorCritic")
        self.backbone = backbone
        feature_size = int(backbone.actor[0].in_features)
        hidden_size = int(backbone.actor[0].out_features)
        self.q_head = nn.Sequential(
            nn.Linear(feature_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    @classmethod
    def from_backbone(cls, backbone: V3ActorCritic) -> "V32ActionCritic":
        return cls(backbone)

    def forward(self, graph: V3StateGraph):
        """Pure-Actor inference path: exactly the legacy two outputs."""
        return self.backbone(graph)

    def forward_with_q(self, graph: V3StateGraph):
        """Return old policy/value outputs and one Q prediction per candidate."""
        logits, state_value, action_features = self.backbone.forward_components(graph)
        if action_features.shape[0] != len(graph.base.action_pairs):
            raise ValueError("Q candidate features do not match legal action order")
        q_values = self.q_head(action_features.detach()).squeeze(-1)
        if q_values.shape != logits.shape:
            raise ValueError("Q output shape does not match policy action support")
        return logits, state_value, q_values
