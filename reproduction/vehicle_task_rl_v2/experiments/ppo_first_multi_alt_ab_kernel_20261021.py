"""First-credit PPO with the original MC vector as normalization reference.

This is intentionally a new-stage copy of the frozen ProgressPPO update loop.
The sole objective change is the normalization reference for treatment actor
advantages; the old optimizer implementation and old artifacts remain read-only.
"""

import numpy as np
import torch
from torch.distributions import Categorical

from experiments.ppo_progress_kernel_20261009 import (
    ProgressPPO, _SIGNAL_DEFAULTS, progress_labels, progress_order)
from vehicle_task_rl.algorithms.ppo import RolloutBuffer, clipped_policy_objective
from vehicle_task_rl.graph.state_graph import batch_state_graphs, build_state_graph


def normalize_first_credit(raw, mc_reference, *, first_indices, device):
    """Leave every later effective actor target equal to MC standardization."""
    raw = np.asarray(raw, dtype=np.float64)
    reference = np.asarray(mc_reference, dtype=np.float64)
    if (raw.ndim != 1 or raw.shape != reference.shape or not len(raw)
            or not np.isfinite(raw).all() or not np.isfinite(reference).all()
            or type(first_indices) is not tuple or not first_indices
            or len(set(first_indices)) != len(first_indices)
            or any(type(index) is not int or not 0 <= index < len(raw)
                   for index in first_indices)):
        raise ValueError("Finite equal-length MC and first-credit vectors required")
    later = np.ones(len(raw), dtype=bool)
    later[list(first_indices)] = False
    if not np.array_equal(raw[later], reference[later]):
        raise ValueError("Later raw actor advantages changed")
    target = torch.as_tensor(raw, dtype=torch.float32, device=device)
    mc = torch.as_tensor(reference, dtype=torch.float32, device=device)
    normalized = (target - mc.mean()) / mc.std(unbiased=False).clamp_min(1e-8)
    comparison = (mc - mc.mean()) / mc.std(unbiased=False).clamp_min(1e-8)
    if not torch.equal(normalized[later], comparison[later]):
        raise ValueError("Later effective PPO actor targets changed")
    return normalized


class FirstCreditPPO(ProgressPPO):
    """ProgressPPO semantics except treatment's MC-reference standardizer."""

    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        if (buffer.advantages is None or buffer.returns is None
                or not hasattr(buffer, "mc_advantages")
                or not hasattr(buffer, "first_indices")):
            raise ValueError("Finished original-MC and first-credit rollout required")
        if self.full_buffer_diagnostics and (not len(buffer)
                or not np.isfinite(buffer.advantages).all()
                or not np.isfinite(buffer.returns).all()
                or not np.isfinite([entry.old_log_prob for entry in buffer.entries]).all()):
            raise FloatingPointError("Nonfinite or empty PPO rollout")
        device = next(self.model.parameters()).device
        advantages = normalize_first_credit(
            buffer.advantages, buffer.mc_advantages,
            first_indices=buffer.first_indices, device=device)
        returns = torch.as_tensor(buffer.returns, dtype=torch.float32, device=device)
        old_log_probs = torch.tensor(
            [entry.old_log_prob for entry in buffer.entries],
            dtype=torch.float32, device=device)
        totals = {"policy_loss": 0.0, "value_loss": 0.0,
                  "entropy": 0.0, "grad_norm": 0.0}
        batches = 0
        kl_total, clip_total, diagnostic_batches = 0.0, 0.0, 0
        early_stop, last_trigger_kl = False, 0.
        optimized, unique, epochs_completed, kl_trigger_batch = 0, set(), 0, 0
        diagnostics = {}
        signal = dict(_SIGNAL_DEFAULTS)
        if self.full_buffer_diagnostics:
            before = self._full_kl(buffer, old_log_probs, device)
            if before is not None:
                diagnostics["full_buffer_kl_before"] = before
        for _ in range(self.epochs):
            if self._stopped():
                break
            order = (torch.randperm(len(buffer), device=device)
                     if self.order_mode == "random" else progress_order(buffer, device=device))
            for start in range(0, len(buffer), self.minibatch_size):
                if self._stopped():
                    break
                batch_indices = order[start:start + self.minibatch_size]
                graphs, selected_actions = [], []
                for tensor_index in batch_indices:
                    index = int(tensor_index.item())
                    entry = buffer.entries[index]
                    graph = entry.graph
                    if graph is None:
                        graph = build_state_graph(
                            entry.instance, entry.observation, self.feature_schema,
                            top_k=self.top_k,
                            action_time_features=self.action_time_features)
                    matches = np.flatnonzero(
                        np.all(graph.action_pairs == np.asarray(entry.action_pair), axis=1))
                    if len(matches) != 1:
                        raise RuntimeError(
                            f"stored action pair {entry.action_pair} maps to {len(matches)} graph edges")
                    graphs.append(graph)
                    selected_actions.append(int(matches[0]))
                batched_graph = batch_state_graphs(graphs).to(device)
                logits, value_tensor = self.model(batched_graph)
                value_tensor = value_tensor.reshape(-1)
                new_log_probs, entropies = [], []
                offset = 0
                for graph, selected in zip(graphs, selected_actions):
                    count = graph.candidate_index.shape[1]
                    distribution = Categorical(logits=logits[offset:offset + count])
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
                    last_trigger_kl = approx_kl
                    kl_trigger_batch = diagnostic_batches
                    break
                selected_advantage = advantages[batch_indices]
                policy_loss = -clipped_policy_objective(
                    new_log_prob, old_log_probs[batch_indices],
                    selected_advantage, self.clip_ratio).mean()
                value_loss = torch.nn.functional.mse_loss(
                    value_tensor, returns[batch_indices])
                loss = (policy_loss + self.value_coefficient * value_loss
                        - self.entropy_coefficient * entropy)
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite PPO loss")
                if self._stopped():
                    break
                auditing = signal["signal_audit_minibatches"] == 0
                if auditing:
                    signal.update(self._signal_gradients(policy_loss, entropy, value_loss))
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm)
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError("non-finite PPO gradient norm")
                if auditing:
                    signal.update(signal_audit_minibatches=1.,
                                  combined_grad_norm=float(grad_norm.detach()),
                                  global_clip_scale=min(
                                      1., self.max_grad_norm / (float(grad_norm.detach()) + 1e-6)))
                if self._stopped():
                    self.optimizer.zero_grad(set_to_none=True)
                    break
                self.optimizer.step()
                optimized += len(batch_indices)
                unique.update(int(index) for index in batch_indices.tolist())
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
                diagnostics["full_buffer_kl_after"] = after
            diagnostics.update(
                optimized_transitions=optimized,
                unique_optimized_transitions=len(unique),
                optimization_coverage=len(unique) / len(buffer),
                epochs_completed=epochs_completed,
                kl_trigger_batch=kl_trigger_batch,
                full_buffer_diagnostics_complete=int(
                    "full_buffer_kl_before" in diagnostics
                    and "full_buffer_kl_after" in diagnostics))
        return_variance = float(np.var(buffer.returns))
        old_values = np.asarray([entry.old_value for entry in buffer.entries])
        explained_variance = (
            1.0 - float(np.var(buffer.returns - old_values)) / return_variance
            if return_variance > 1e-12 else 0.0)
        labels = progress_labels(buffer)
        return {
            "progress_balanced_order": float(self.order_mode == "progress_balanced"),
            "trigger_minibatch_kl": last_trigger_kl,
            **{"unique_progress_" + str(q): sum(labels[index] == q for index in unique)
               for q in range(4)},
            **signal, **diagnostics,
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
            "mc_reference_normalization": 1.,
            "later_effective_target_delta_max": 0.,
        }
