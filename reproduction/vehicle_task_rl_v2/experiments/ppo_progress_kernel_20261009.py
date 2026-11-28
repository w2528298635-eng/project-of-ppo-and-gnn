"""Progress-stratified epoch ordering; original PPO constraints unchanged."""
import numpy as np
import torch
from torch.distributions import Categorical
from vehicle_task_rl.algorithms.ppo import PPO, RolloutBuffer, clipped_policy_objective
from vehicle_task_rl.graph.state_graph import batch_state_graphs, build_state_graph
from vehicle_task_rl.domain import DatasetSplit

def progress_labels(buffer):
    labels=[]
    for e in buffer.entries:
        n=e.instance.n_tasks
        remaining=e.observation.remaining_mask
        if e.instance.split!=DatasetSplit.TRAIN or n<=0 or remaining.shape!=(n,):
            raise ValueError('Distinct finite TRAIN progress states required')
        step=n-int(np.count_nonzero(remaining))
        if not 0<=step<n:
            raise ValueError('Stored progress is outside a complete day')
        labels.append(step*4//n)
    return labels

def progress_order(buffer,*,device):
    labels=progress_labels(buffer)
    groups=[[i for i,q in enumerate(labels) if q==b] for b in range(4)]
    if not labels or len({len(g) for g in groups})!=1:
        raise ValueError('Four nonempty equal progress strata required; no padding or weights')
    shuffled=[]
    for g in groups:
        indices=torch.tensor(g,dtype=torch.long,device=device)
        shuffled.append(indices[torch.randperm(len(g),device=device)])
    return torch.stack(shuffled,dim=1).reshape(-1)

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


class ProgressPPO(PPO):
    """Original PPO semantics plus one read-only gradient audit per update.

    Constructor and full-buffer KL implementation are inherited unchanged.
    The update loop is intentionally explicit to avoid monkeypatching old code.
    """
    def __init__(self,*args,order_mode='random',**kwargs):
        if order_mode not in ('random','progress_balanced'):
            raise ValueError('Only frozen epoch-order treatments are allowed')
        self.order_mode=order_mode
        super().__init__(*args,**kwargs)
        if order_mode=='progress_balanced' and self.minibatch_size%4:
            raise ValueError('Balanced minibatch must be divisible by four; no padding')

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
        last_trigger_kl=0.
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
            order = (torch.randperm(len(buffer), device=device) if self.order_mode=='random'
                     else progress_order(buffer,device=device))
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
                    last_trigger_kl=approx_kl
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
        labels=progress_labels(buffer)
        return {
            'progress_balanced_order':float(self.order_mode=='progress_balanced'),
            'trigger_minibatch_kl':last_trigger_kl,
            **{'unique_progress_'+str(q):sum(labels[i]==q for i in unique) for q in range(4)},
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
