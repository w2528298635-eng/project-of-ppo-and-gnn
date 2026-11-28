"""Bounded PPO signal experiment; existing production PPO remains read-only.

Relative advantages change both the estimator and temporal credit assignment.
Critic input detach does not remove its head's contribution to global clipping.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from torch.distributions import Categorical

from vehicle_task_rl.algorithms.ppo import PPO, RolloutBuffer, clipped_policy_objective, compute_gae
from vehicle_task_rl.graph.state_graph import batch_state_graphs, build_state_graph


def finish_relative(buffer: RolloutBuffer) -> dict[str, float]:
    """Four complete trajectories per day; scalar leave-one-out advantage per path.

    Validate the whole batch before publishing targets. The critic still receives
    gamma=1, lambda=1 reward-to-go targets, not the relative trajectory advantage.
    """
    if not buffer.entries:
        raise ValueError('relative rollout cannot be empty')
    groups = defaultdict(list)
    canonical = {}
    start = 0
    for index, entry in enumerate(buffer.entries):
        if not np.isfinite([entry.reward, entry.old_value, entry.old_log_prob]).all():
            raise FloatingPointError('non-finite relative rollout entry')
        first = buffer.entries[start]
        if entry.instance != first.instance:
            raise ValueError('trajectory changes day before terminal boundary')
        step = index - start
        remaining = entry.observation.remaining_mask
        if (remaining.shape != (entry.instance.n_tasks,) or
                int(np.count_nonzero(remaining)) != entry.instance.n_tasks - step):
            raise ValueError('trajectory must start at the complete day and advance one task per step')
        task = entry.action_pair[1]
        if task < 0 or task >= entry.instance.n_tasks or not remaining[task]:
            raise ValueError('trajectory action does not select a remaining task')
        if step:
            previous = buffer.entries[index - 1]
            expected = np.array(previous.observation.remaining_mask, copy=True)
            expected[previous.action_pair[1]] = False
            if not np.array_equal(remaining, expected):
                raise ValueError('trajectory remaining-task transition is inconsistent')
        if entry.done:
            if step + 1 != entry.instance.n_tasks:
                raise ValueError('terminal trajectory is not a complete day')
            key = entry.instance.instance_id
            if key in canonical and canonical[key] != entry.instance:
                raise ValueError('same day ID has unequal instances')
            canonical[key] = entry.instance
            total = float(np.sum([e.reward for e in buffer.entries[start:index + 1]], dtype=np.float64))
            if not np.isfinite(total):
                raise FloatingPointError('non-finite trajectory reward total')
            groups[key].append((start, index + 1, total))
            start = index + 1
    if start != len(buffer):
        raise ValueError('relative rollout ends in a partial trajectory')
    if any(len(paths) != 4 for paths in groups.values()):
        raise ValueError('every day requires exactly four complete trajectories')
    advantages = np.empty(len(buffer), dtype=np.float64)
    reward_spreads = []
    for paths in groups.values():
        reward_spreads.append(float(np.std([path[2] for path in paths])))
        for path_index, (begin, end, total) in enumerate(paths):
            others = [path[2] for i, path in enumerate(paths) if i != path_index]
            advantages[begin:end] = total - float(np.mean(others))
    _, returns = compute_gae(
        np.asarray([entry.reward for entry in buffer.entries]),
        np.asarray([entry.old_value for entry in buffer.entries]),
        np.asarray([entry.done for entry in buffer.entries]), 1., 1.)
    if (not np.isfinite(advantages).all() or not np.isfinite(returns).all() or
            not np.isfinite(reward_spreads).all()):
        raise FloatingPointError('non-finite relative advantages or MC targets')
    buffer.advantages, buffer.returns = advantages, returns
    return dict(relative_day_groups=float(len(groups)),
                relative_zero_spread_groups=float(sum(spread == 0 for spread in reward_spreads)),
                relative_reward_std_mean=float(np.mean(reward_spreads)))


def install_critic_isolation(model):
    """Detach only the tensor entering the existing critic; return removable hook."""
    def detach_input(_module, inputs):
        if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
            raise TypeError('critic isolation expects one tensor input')
        return (inputs[0].detach(),)
    return model.critic.register_forward_pre_hook(detach_input)


_SIGNAL_DEFAULTS = {
    'signal_audit_minibatches': 0.,
    'actor_shared_grad_norm': 0.,
    'value_shared_grad_norm': 0.,
    'shared_grad_cosine': 0.,
    'critic_head_grad_norm': 0.,
    'combined_grad_norm': 0.,
    'global_clip_scale': 0.,
}


def _gradient_vector(gradients, parameters):
    return torch.cat([(torch.zeros_like(p) if g is None else g.detach()).reshape(-1)
                      for g, p in zip(gradients, parameters)])


class SignalPPO(PPO):
    """Original PPO semantics plus one read-only gradient audit per update.

    Constructor and full-buffer KL implementation are inherited unchanged.
    The update loop is intentionally explicit to avoid monkeypatching old code.
    """
    def _signal_gradients(self, policy_loss, entropy, value_loss):
        shared = [p for name, p in self.model.named_parameters()
                  if p.requires_grad and not name.startswith(('actor.', 'edge_encoder.', 'critic.'))]
        head = [p for p in self.model.critic.parameters() if p.requires_grad]
        if not shared or not head:
            raise ValueError('signal audit requires trainable shared backbone and critic head')
        actor_grad = torch.autograd.grad(policy_loss - self.entropy_coefficient * entropy,
                                        shared, retain_graph=True, allow_unused=True)
        value_grad = torch.autograd.grad(self.value_coefficient * value_loss,
                                        shared + head, retain_graph=True, allow_unused=True)
        actor = _gradient_vector(actor_grad, shared)
        value = _gradient_vector(value_grad[:len(shared)], shared)
        critic = _gradient_vector(value_grad[len(shared):], head)
        actor_norm, value_norm = actor.norm(), value.norm()
        cosine = float(torch.dot(actor, value) / (actor_norm * value_norm)) if (
            float(actor_norm) > 0 and float(value_norm) > 0) else 0.
        result = dict(actor_shared_grad_norm=float(actor_norm),
                      value_shared_grad_norm=float(value_norm),
                      shared_grad_cosine=cosine, critic_head_grad_norm=float(critic.norm()))
        if not all(np.isfinite(v) for v in result.values()):
            raise FloatingPointError('non-finite signal gradient audit')
        return result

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
        signal = dict(_SIGNAL_DEFAULTS)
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
                auditing = signal['signal_audit_minibatches'] == 0
                if auditing:
                    signal.update(self._signal_gradients(policy_loss, entropy, value_loss))
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError("non-finite PPO gradient norm")
                if auditing:
                    signal.update(signal_audit_minibatches=1., combined_grad_norm=float(grad_norm.detach()),
                                  global_clip_scale=min(1., self.max_grad_norm / (float(grad_norm.detach()) + 1e-6)))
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
            **signal,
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
