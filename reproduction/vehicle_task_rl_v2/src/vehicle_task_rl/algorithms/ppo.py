"""Numerically explicit PPO and GAE primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch.distributions import Categorical

from vehicle_task_rl.domain import DailyInstance
from vehicle_task_rl.env.scheduling import SchedulingObservation
from vehicle_task_rl.graph.state_graph import (
    FeatureSchema,
    StateGraph,
    batch_state_graphs,
    build_state_graph,
)
from vehicle_task_rl.models.actor_critic import HeteroActorCritic


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    dones = np.asarray(dones, dtype=np.bool_)
    if not (rewards.shape == values.shape == dones.shape):
        raise ValueError("rewards, values, and dones must have identical shapes")
    advantages = np.zeros_like(rewards)
    carry = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        nonterminal = 0.0 if dones[index] else 1.0
        next_value = values[index + 1] if index + 1 < len(values) else 0.0
        delta = rewards[index] + gamma * next_value * nonterminal - values[index]
        carry = delta + gamma * gae_lambda * nonterminal * carry
        advantages[index] = carry
    return advantages, advantages + values


def clipped_policy_objective(
    new_log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    advantages: torch.Tensor,
    clip_ratio: float,
) -> torch.Tensor:
    ratio = torch.exp(new_log_prob - old_log_prob)
    clipped = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio)
    return torch.minimum(ratio * advantages, clipped * advantages)


def _snapshot(observation: SchedulingObservation) -> SchedulingObservation:
    arrays = []
    for value in (
        observation.vehicle_available,
        observation.vehicle_last_task,
        observation.vehicle_workload,
        observation.remaining_mask,
    ):
        copy = np.array(value, copy=True)
        copy.setflags(write=False)
        arrays.append(copy)
    allowed = observation.allowed_action_pairs
    if allowed is not None:
        allowed = np.array(allowed, copy=True)
        allowed.setflags(write=False)
    return SchedulingObservation(*arrays, allowed_action_pairs=allowed)


@dataclass(frozen=True, slots=True)
class RolloutEntry:
    instance: DailyInstance
    observation: SchedulingObservation
    action_pair: tuple[int, int]
    old_log_prob: float
    old_value: float
    reward: float
    done: bool
    graph: StateGraph | None = None


class RolloutBuffer:
    def __init__(self) -> None:
        self.entries: list[RolloutEntry] = []
        self.advantages: np.ndarray | None = None
        self.returns: np.ndarray | None = None

    def add(
        self,
        instance: DailyInstance,
        observation: SchedulingObservation,
        action_pair: tuple[int, int],
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
        *,
        graph: StateGraph | None = None,
    ) -> None:
        self.entries.append(
            RolloutEntry(
                instance=instance,
                observation=_snapshot(observation),
                action_pair=tuple(map(int, action_pair)),
                old_log_prob=float(log_prob),
                old_value=float(value),
                reward=float(reward),
                done=bool(done),
                graph=graph,
            )
        )

    def finish(self, gamma: float, gae_lambda: float) -> None:
        if not self.entries:
            raise ValueError("cannot finish an empty rollout")
        self.advantages, self.returns = compute_gae(
            np.asarray([entry.reward for entry in self.entries]),
            np.asarray([entry.old_value for entry in self.entries]),
            np.asarray([entry.done for entry in self.entries]),
            gamma,
            gae_lambda,
        )

    def __len__(self) -> int:
        return len(self.entries)


class PPO:
    def __init__(
        self,
        model: HeteroActorCritic,
        optimizer: torch.optim.Optimizer,
        feature_schema: FeatureSchema,
        *,
        top_k: int = 5,
        clip_ratio: float = 0.2,
        entropy_coefficient: float = 0.01,
        value_coefficient: float = 0.5,
        max_grad_norm: float = 0.5,
        epochs: int = 4,
        minibatch_size: int = 32,
        action_time_features: bool | None = None,
        target_kl: float | None = None,
        full_buffer_diagnostics: bool = False,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.feature_schema = feature_schema
        self.top_k = top_k
        self.clip_ratio = clip_ratio
        self.entropy_coefficient = entropy_coefficient
        self.value_coefficient = value_coefficient
        self.max_grad_norm = max_grad_norm
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.action_time_features = (
            getattr(model, "candidate_feature_size", 1) == 3
            if action_time_features is None else action_time_features
        )
        if target_kl is not None and (not np.isfinite(target_kl) or target_kl <= 0):
            raise ValueError("target KL must be finite and positive")
        if epochs <= 0 or minibatch_size <= 0:
            raise ValueError("PPO epochs and minibatch size must be positive")
        self.target_kl = target_kl
        self.full_buffer_diagnostics = full_buffer_diagnostics
        self.should_stop = should_stop

    def _stopped(self) -> bool:
        return self.should_stop is not None and self.should_stop()

    def _full_kl(self, buffer, old_log_probs, device):
        total = 0.
        with torch.no_grad():
            for start in range(0, len(buffer), self.minibatch_size):
                if self._stopped():
                    return None
                entries = buffer.entries[start:start + self.minibatch_size]
                graphs = [e.graph if e.graph is not None else build_state_graph(
                    e.instance, e.observation, self.feature_schema, top_k=self.top_k,
                    action_time_features=self.action_time_features) for e in entries]
                logits, _ = self.model(batch_state_graphs(graphs).to(device))
                offset = 0
                for k, (entry, graph) in enumerate(zip(entries, graphs)):
                    match = np.flatnonzero(np.all(graph.action_pairs == entry.action_pair, axis=1))
                    if len(match) != 1:
                        raise RuntimeError('diagnostic action missing from graph')
                    count = len(graph.action_pairs)
                    log_prob = Categorical(logits=logits[offset:offset + count]).log_prob(
                        torch.tensor(int(match[0]), device=device))
                    log_ratio = log_prob - old_log_probs[start + k]
                    value = float(log_ratio.exp() - 1 - log_ratio)
                    if not np.isfinite(value):
                        raise FloatingPointError('non-finite full buffer KL')
                    total += value
                    offset += count
        return total / len(buffer)

    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        if buffer.advantages is None or buffer.returns is None:
            raise ValueError("rollout must be finished before PPO update")
        if self.full_buffer_diagnostics and (not len(buffer) or not np.isfinite(buffer.advantages).all() or
                not np.isfinite(buffer.returns).all() or not np.isfinite(
                    [e.old_log_prob for e in buffer.entries]).all()):
            raise FloatingPointError('non-finite or empty rollout')
        device = next(self.model.parameters()).device
        advantages = torch.as_tensor(buffer.advantages, dtype=torch.float32, device=device)
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
        returns = torch.as_tensor(buffer.returns, dtype=torch.float32, device=device)
        old_log_probs = torch.tensor(
            [entry.old_log_prob for entry in buffer.entries], dtype=torch.float32, device=device
        )
        totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "grad_norm": 0.0}
        batches = 0
        kl_total, clip_total, diagnostic_batches = 0.0, 0.0, 0
        early_stop = False
        optimized, unique, epochs_completed, kl_trigger_batch = 0, set(), 0, 0
        diagnostics = {}
        if self.full_buffer_diagnostics:
            before = self._full_kl(buffer, old_log_probs, device)
            if before is not None:
                diagnostics['full_buffer_kl_before'] = before
        for _ in range(self.epochs):
            if self._stopped():
                break
            order = torch.randperm(len(buffer), device=device)
            for start in range(0, len(buffer), self.minibatch_size):
                if self._stopped():
                    break
                batch_indices = order[start : start + self.minibatch_size]
                graphs = []
                selected_actions = []
                for tensor_index in batch_indices:
                    index = int(tensor_index.item())
                    entry = buffer.entries[index]
                    graph = entry.graph
                    if graph is None:
                        graph = build_state_graph(
                            entry.instance,
                            entry.observation,
                            self.feature_schema,
                            top_k=self.top_k,
                            action_time_features=self.action_time_features,
                        )
                    matches = np.flatnonzero(
                        np.all(graph.action_pairs == np.asarray(entry.action_pair), axis=1)
                    )
                    if len(matches) != 1:
                        raise RuntimeError(
                            f"stored action pair {entry.action_pair} maps to {len(matches)} graph edges"
                        )
                    graphs.append(graph)
                    selected_actions.append(int(matches[0]))
                batched_graph = batch_state_graphs(graphs).to(device)
                logits, value_tensor = self.model(batched_graph)
                value_tensor = value_tensor.reshape(-1)
                new_log_probs, entropies = [], []
                offset = 0
                for graph, selected in zip(graphs, selected_actions):
                    count = graph.candidate_index.shape[1]
                    distribution = Categorical(logits=logits[offset : offset + count])
                    action = torch.tensor(selected, device=device)
                    new_log_probs.append(distribution.log_prob(action))
                    entropies.append(distribution.entropy())
                    offset += count
                new_log_prob = torch.stack(new_log_probs)
                entropy = torch.stack(entropies).mean()
                with torch.no_grad():
                    log_ratio = new_log_prob - old_log_probs[batch_indices]
                    ratio = log_ratio.exp()
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean())
                    clip_fraction = float(((ratio - 1.0).abs() > self.clip_ratio).float().mean())
                if not np.isfinite(approx_kl):
                    raise FloatingPointError("non-finite PPO KL")
                kl_total += approx_kl
                clip_total += clip_fraction
                diagnostic_batches += 1
                if self.target_kl is not None and approx_kl > 1.5 * self.target_kl:
                    early_stop = True
                    kl_trigger_batch = diagnostic_batches
                    break
                selected_advantage = advantages[batch_indices]
                policy_loss = -clipped_policy_objective(
                    new_log_prob,
                    old_log_probs[batch_indices],
                    selected_advantage,
                    self.clip_ratio,
                ).mean()
                value_loss = torch.nn.functional.mse_loss(value_tensor, returns[batch_indices])
                loss = policy_loss + self.value_coefficient * value_loss - self.entropy_coefficient * entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite PPO loss")
                if self._stopped():
                    break
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError("non-finite PPO gradient norm")
                if self._stopped():
                    self.optimizer.zero_grad(set_to_none=True)
                    break
                self.optimizer.step()
                optimized += len(batch_indices)
                unique.update(int(k) for k in batch_indices.tolist())
                totals["policy_loss"] += float(policy_loss.detach())
                totals["value_loss"] += float(value_loss.detach())
                totals["entropy"] += float(entropy.detach())
                totals["grad_norm"] += float(grad_norm.detach())
                batches += 1
            else:
                epochs_completed += 1
            if early_stop or self._stopped():
                break
        if self.full_buffer_diagnostics:
            after = self._full_kl(buffer, old_log_probs, device)
            if after is not None:
                diagnostics['full_buffer_kl_after'] = after
            diagnostics.update(optimized_transitions=optimized, unique_optimized_transitions=len(unique),
                               optimization_coverage=len(unique) / len(buffer), epochs_completed=epochs_completed,
                               kl_trigger_batch=kl_trigger_batch,
                               full_buffer_diagnostics_complete=int('full_buffer_kl_before' in diagnostics and
                                                                    'full_buffer_kl_after' in diagnostics))
        return_variance = float(np.var(buffer.returns))
        old_values = np.asarray([entry.old_value for entry in buffer.entries])
        explained_variance = (
            1.0 - float(np.var(buffer.returns - old_values)) / return_variance
            if return_variance > 1e-12 else 0.0
        )
        return {
            **diagnostics,
            **{key: value / max(batches, 1) for key, value in totals.items()},
            "approx_kl": kl_total / max(diagnostic_batches, 1),
            "clip_fraction": clip_total / max(diagnostic_batches, 1),
            "kl_early_stop": float(early_stop),
            "ppo_minibatches": float(batches),
            "explained_variance": explained_variance,
            "return_mean": float(np.mean(buffer.returns)),
            "return_std": float(np.std(buffer.returns)),
            "advantage_mean": float(np.mean(buffer.advantages)),
            "advantage_std": float(np.std(buffer.advantages)),
        }
