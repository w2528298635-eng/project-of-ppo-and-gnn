"""Original PPO update with one optional frozen-BC full-distribution penalty.

This explicit update exists to avoid altering any historical PPO source or
injecting a post-clip gradient through an optimizer hook.
"""

import math

import numpy as np
import torch
from torch.distributions import Categorical

from experiments.ppo_bc_anchor_20261013 import categorical_reference_kl
from experiments.ppo_progress_kernel_20261009 import progress_labels
from vehicle_task_rl.algorithms.ppo import PPO, RolloutBuffer, clipped_policy_objective
from vehicle_task_rl.graph.state_graph import batch_state_graphs, build_state_graph


class AnchoredPPO(PPO):
    def __init__(self, *args, reference, beta: float, **kwargs):
        if beta not in (0., 1.) or not math.isfinite(beta):
            raise ValueError("Only frozen beta=0 or beta=1 treatment is allowed")
        super().__init__(*args, **kwargs)
        if reference is self.model or next(reference.parameters()).device != next(self.model.parameters()).device:
            raise ValueError("Distinct same-device BC reference required")
        self.reference = reference.eval()
        for parameter in self.reference.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        self.beta = beta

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
        ref_kl_total = 0.0
        early_stop = False
        optimized, unique, epochs_completed, kl_trigger_batch = 0, set(), 0, 0
        trigger_kl = 0.0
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
                            entry.instance, entry.observation, self.feature_schema,
                            top_k=self.top_k, action_time_features=self.action_time_features,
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
                counts = []
                offset = 0
                for graph, selected in zip(graphs, selected_actions):
                    count = graph.candidate_index.shape[1]
                    counts.append(count)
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
                    trigger_kl = approx_kl
                    kl_trigger_batch = diagnostic_batches
                    break
                selected_advantage = advantages[batch_indices]
                policy_loss = -clipped_policy_objective(
                    new_log_prob, old_log_probs[batch_indices], selected_advantage,
                    self.clip_ratio,
                ).mean()
                value_loss = torch.nn.functional.mse_loss(value_tensor, returns[batch_indices])
                base_loss = policy_loss + self.value_coefficient * value_loss - self.entropy_coefficient * entropy
                with torch.no_grad():
                    reference_logits, _ = self.reference(batched_graph)
                if reference_logits.shape != logits.shape:
                    raise ValueError("BC reference action support shape changed")
                if self.beta == 0.:
                    with torch.no_grad():
                        anchor_kl = categorical_reference_kl(reference_logits, logits.detach(), counts).mean()
                    loss = base_loss
                else:
                    anchor_kl = categorical_reference_kl(reference_logits, logits, counts).mean()
                    loss = base_loss + self.beta * anchor_kl
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite anchored PPO loss")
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
                ref_kl_total += float(anchor_kl.detach())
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
        labels = progress_labels(buffer)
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
            "reference_kl": ref_kl_total / max(batches, 1),
            "progress_balanced_order": 0.,
            "trigger_minibatch_kl": trigger_kl,
            **{f"unique_progress_{q}": sum(labels[i] == q for i in unique) for q in range(4)},
        }
