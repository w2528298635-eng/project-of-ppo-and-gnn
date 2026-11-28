"""PPO updates with an auxiliary detached action-value critic."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np
import torch
import torch.nn.functional as F

from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.rebuild.v3_graph import (
    V3GraphSchema,
    V3StateGraph,
    batch_v3_state_graphs,
    build_state_graph_template,
    build_v3_state_graph,
)
from vehicle_task_rl.rebuild.v3_micro_ppo import (
    MicroEntry, episode_returns, micro_ppo_update,
)
from vehicle_task_rl.rebuild.v32_counterfactual_branch import (
    PairReceipt,
    rollout_pair,
    select_branch_spec,
    select_random_flexible_spec,
)
from vehicle_task_rl.rebuild.v32_action_critic import V32ActionCritic


@dataclass(frozen=True, slots=True)
class PPOEntry:
    graph: V3StateGraph
    action_pairs: tuple[tuple[int, int], ...]
    action: int
    old_logits: torch.Tensor
    old_value: float
    mc_return: float
    q_advantage_selected: bool = False
    branch_targets: tuple[tuple[tuple[int, int], float], ...] = ()
    reward: float = 0.0
    done: bool = False


def collect_counterfactual_rollout(
    model,
    days,
    schema: V3GraphSchema,
    *,
    arm: str,
    day_rng: np.random.Generator,
    actor_rng: torch.Generator,
    branch_seed: int,
    branch_repeats: int = 2,
    matched_gate_ids: set[str] | None = None,
    device: str | torch.device,
    should_stop=lambda: False,
) -> tuple[list[PPOEntry], list[dict]]:
    """Collect shared-protocol on-policy days and optional C/D continuations.

    Each arm shuffles an identical input sequence from an identically seeded
    ``day_rng`` and samples with an independent actor RNG stream. C uses the
    earliest observable scarcity gate. D is sampled uniformly from flexible
    state/task candidates on the original path only when that day has a C gate,
    preserving matched branch counts. No complete day is cut at 720 minutes.
    """

    if arm not in {"A", "B", "C", "D"}:
        raise ValueError("unknown counterfactual PPO arm")
    days = tuple(days)
    if not days or branch_repeats < 1 or branch_seed < 0:
        raise ValueError("rollout requires TRAIN days and valid branch seeds")
    order = list(days)
    day_rng.shuffle(order)
    entries: list[PPOEntry] = []
    day_rows: list[dict] = []
    device = torch.device(device)
    model.eval()

    for day_index, day in enumerate(order):
        if should_stop():
            raise TimeoutError("counterfactual rollout stopped at day boundary")
        env = VehicleTaskEnv(balance_lambda=0.0, reward_scale_min=720.0,
                             day_horizon_min=None)
        observation = env.reset(day)
        template = build_state_graph_template(day, schema.base)
        episode: list[dict] = []
        path_states = []
        path_prefixes: list[tuple[tuple[int, int], ...]] = []
        action_path: list[tuple[int, int]] = []
        gate_spec = None
        gate_prefix = None
        total_tardiness = 0.0
        max_completion = 0.0

        with torch.no_grad():
            for step_index in range(day.n_tasks):
                graph = build_v3_state_graph(day, observation, schema,
                                             template=template)
                legal = env.feasible_actions()
                if not np.array_equal(graph.base.action_pairs, legal):
                    raise ValueError("graph action support differs from physical environment")
                logits, value = model(graph.to(device))
                if (not torch.isfinite(logits).all()
                        or not torch.isfinite(value).all()
                        or len(logits) != len(legal)):
                    raise FloatingPointError("nonfinite or misaligned actor output")
                if gate_spec is None and arm in {"B", "C", "D"}:
                    candidate = select_branch_spec(
                        day, observation, legal, step_index=step_index)
                    if candidate is not None:
                        gate_spec = candidate
                        gate_prefix = tuple(action_path)
                path_states.append((step_index, observation, np.array(legal, copy=True)))
                path_prefixes.append(tuple(action_path))
                probabilities = torch.softmax(logits, dim=0)
                action_index = int(torch.multinomial(
                    probabilities, 1, generator=actor_rng).item())
                chosen_pair = tuple(map(int, legal[action_index]))
                next_observation, reward, done, info = env.step(action_index)
                action_path.append(chosen_pair)
                episode.append({
                    "graph": graph,
                    "action_pairs": tuple(tuple(map(int, pair)) for pair in legal.tolist()),
                    "action": action_index,
                    "old_logits": logits.detach().cpu().float(),
                    "old_value": float(value),
                    "reward": float(reward),
                    "done": bool(done),
                })
                total_tardiness += float(info["tardiness_min"])
                max_completion = max(max_completion, float(info["completion_min"]))
                observation = next_observation

        if (not episode or not episode[-1]["done"]
                or len(episode) != day.n_tasks
                or not math.isclose(total_tardiness,
                                    -sum(item["reward"] for item in episode) * 720.0,
                                    abs_tol=1e-6)):
            raise ValueError("original PPO path incomplete or reward-inconsistent")

        returns = episode_returns(
            np.asarray([item["reward"] for item in episode], dtype=np.float64),
            np.asarray([item["done"] for item in episode], dtype=np.bool_),
        )
        episode_entries = [PPOEntry(
            graph=item["graph"], action_pairs=item["action_pairs"],
            action=item["action"], old_logits=item["old_logits"],
            old_value=item["old_value"], mc_return=float(returns[index]),
            reward=item["reward"], done=item["done"])
            for index, item in enumerate(episode)]

        branch_receipt: PairReceipt | None = None
        branch_spec = None
        branch_prefix = None
        q_state_index = None
        matched_gate = (matched_gate_ids is None
                        or day.instance_id in matched_gate_ids)
        if arm == "D":
            if matched_gate:
                branch_spec = select_random_flexible_spec(
                    day, path_states,
                    rng=np.random.default_rng(int(branch_seed) + day_index))
                if branch_spec is None and matched_gate_ids is not None:
                    raise ValueError("matched D control lacks a flexible gate state")
                if branch_spec is not None:
                    branch_prefix = path_prefixes[branch_spec.step_index]
                    q_state_index = branch_spec.step_index
            # If C had no gate for this sampled day, D gets no branch or Q state.
        elif gate_spec is not None:
            if arm == "D":
                raise AssertionError("D branch selection is handled above")
            elif arm == "C":
                branch_spec = gate_spec
                branch_prefix = gate_prefix
                q_state_index = branch_spec.step_index
            if arm == "B":
                q_state_index = (branch_spec.step_index if branch_spec is not None
                                 else gate_spec.step_index)
        if q_state_index is not None:
            episode_entries[q_state_index] = replace(
                episode_entries[q_state_index], q_advantage_selected=True)

        if arm in {"C", "D"} and branch_spec is not None:
            branch_receipt = rollout_pair(
                model, day, branch_prefix, branch_spec,
                rng_state=int(branch_seed) + day_index * 10_000,
                repeats=branch_repeats, schema=schema, device=device)
            targets = []
            for branch_index, pair in enumerate(branch_spec.action_pairs):
                continuations = (branch_receipt.high_continuations if branch_index == 0
                                 else branch_receipt.low_continuations)
                target = float(np.mean([row.suffix_reward_sum
                                        for row in continuations]))
                targets.append((pair, target))
            target_index = branch_spec.step_index
            episode_entries[target_index] = replace(
                episode_entries[target_index],
                branch_targets=tuple(targets))

        q_pair_predictions = None
        if arm in {"C", "D"} and branch_spec is not None:
            target_entry = episode_entries[branch_spec.step_index]
            model.eval()
            with torch.no_grad():
                _logits, _value, q_values = model.forward_with_q(
                    target_entry.graph.to(device))
            pair_positions = []
            for pair in branch_spec.action_pairs:
                matches = [index for index, candidate in
                                   enumerate(target_entry.action_pairs)
                           if candidate == pair]
                if len(matches) != 1:
                    raise ValueError("diagnostic branch pair missing from legal support")
                pair_positions.append(matches[0])
            q_pair_predictions = [float(q_values[index]) for index in pair_positions]

        entries.extend(episode_entries)
        day_rows.append({
            "instance_id": day.instance_id,
            "total_tardiness_min": total_tardiness,
            "max_completion_min": max_completion,
            "within_720": max_completion <= 720.0,
            "gate_found": gate_spec is not None,
            "q_state_step": q_state_index,
            "branch_spec": branch_spec,
            "branch_receipt": branch_receipt,
            "q_pair_predictions": q_pair_predictions,
        })
    return entries, day_rows


def vcritic_ppo_update(model, optimizer, entries: list[PPOEntry], *,
                       epochs: int = 4, effective_batch: int = 32,
                       microbatch: int = 2, target_kl: float = 0.02,
                       rng: np.random.Generator | None = None,
                       should_stop=lambda: False) -> dict:
    """Run the original V-Critic PPO update on the shared collector entries."""

    if not entries or not entries[-1].done:
        raise ValueError("V-Critic batch must contain complete episodes")
    micro_entries = [MicroEntry(entry.graph, entry.action, entry.old_logits,
                               entry.old_value, entry.reward, entry.done)
                     for entry in entries]
    stats = micro_ppo_update(
        model, optimizer, micro_entries, epochs=epochs,
        microbatch=microbatch, effective_batch=effective_batch,
        target_kl=target_kl, rng=rng, should_stop=should_stop)
    # Guard collector labels against any accidental change in episode boundaries.
    observed = episode_returns(
        np.asarray([entry.reward for entry in entries], dtype=np.float64),
        np.asarray([entry.done for entry in entries], dtype=np.bool_))
    expected = np.asarray([entry.mc_return for entry in entries], dtype=np.float64)
    if not np.allclose(observed, expected, rtol=0, atol=1e-7):
        raise ValueError("V-Critic entries disagree with original MC return labels")
    return stats


def compute_counterfactual_advantages(
    returns: torch.Tensor,
    old_values: torch.Tensor,
    old_logits: tuple[torch.Tensor, ...],
    old_q_values: tuple[torch.Tensor, ...],
    actions: torch.Tensor,
    selected: torch.Tensor,
    *,
    update_index: int,
) -> torch.Tensor:
    """Use frozen Q-vs-old-policy baseline only after its warm-up period."""

    count = len(old_logits)
    if (returns.shape != (count,) or old_values.shape != (count,)
            or old_q_values and len(old_q_values) != count
            or actions.shape != (count,) or selected.shape != (count,)):
        raise ValueError("advantage inputs have inconsistent batch sizes")
    result = returns - old_values
    if update_index <= 10 or not old_q_values:
        return result
    result = result.clone()
    for index in range(count):
        if not bool(selected[index]):
            continue
        logits = old_logits[index].to(returns.device, dtype=returns.dtype)
        q_values = old_q_values[index].to(returns.device, dtype=returns.dtype)
        action = int(actions[index])
        if (logits.ndim != 1 or q_values.shape != logits.shape
                or not 0 <= action < len(logits)
                or not torch.isfinite(logits).all()
                or not torch.isfinite(q_values).all()):
            raise ValueError("Q advantage action support is invalid")
        probabilities = torch.softmax(logits, dim=0)
        result[index] = q_values[action] - torch.sum(probabilities * q_values)
    return result


def counterfactual_ppo_update(
    model: V32ActionCritic,
    optimizer,
    entries: list[PPOEntry],
    *,
    arm: str,
    update_index: int,
    epochs: int = 4,
    effective_batch: int = 32,
    microbatch: int = 2,
    target_kl: float = 0.02,
    entropy_coefficient: float = 0.01,
    value_coefficient: float = 0.5,
    q_coefficient: float = 1.0,
    gradient_norm_clip: float = 0.5,
    rng: np.random.Generator | None = None,
    should_stop=lambda: False,
) -> dict:
    """One frozen-rollout PPO update for Q-Critic arms B/C/D.

    Actual sampled actions receive Monte-Carlo return-to-go Q targets. Paired
    branch labels add targets only at their preselected states. The old Q and
    old policy are snapshotted before optimization; Actor advantages therefore
    never use a Q value trained on the same rollout.
    """

    if not isinstance(model, V32ActionCritic):
        raise TypeError("counterfactual update requires V32ActionCritic")
    if arm not in {"B", "C", "D"}:
        raise ValueError("Q-Critic PPO supports arms B, C, and D")
    if not entries:
        raise ValueError("empty counterfactual PPO batch")
    if (epochs < 1 or microbatch < 1 or effective_batch < microbatch
            or effective_batch % microbatch or target_kl <= 0
            or not 0 <= entropy_coefficient or value_coefficient < 0
            or q_coefficient < 0 or gradient_norm_clip <= 0):
        raise ValueError("invalid frozen counterfactual PPO configuration")

    device = next(model.parameters()).device
    returns = torch.tensor([entry.mc_return for entry in entries],
                           dtype=torch.float32, device=device)
    old_values = torch.tensor([entry.old_value for entry in entries],
                              dtype=torch.float32, device=device)
    actions = torch.tensor([entry.action for entry in entries],
                           dtype=torch.long, device=device)
    selected = torch.tensor([entry.q_advantage_selected for entry in entries],
                            dtype=torch.bool, device=device)
    old_logits = tuple(entry.old_logits.detach().to(device=device, dtype=torch.float32)
                       for entry in entries)
    if (not torch.isfinite(returns).all() or not torch.isfinite(old_values).all()
            or any(not torch.isfinite(logits).all() for logits in old_logits)):
        raise FloatingPointError("nonfinite frozen rollout targets")

    model.eval()
    old_q_values = []
    with torch.no_grad():
        for entry, logits in zip(entries, old_logits):
            expected_pairs = tuple(tuple(map(int, pair))
                                   for pair in entry.graph.base.action_pairs.tolist())
            if expected_pairs != entry.action_pairs:
                raise ValueError("entry action support differs from graph candidate order")
            if logits.ndim != 1 or len(logits) != len(entry.action_pairs):
                raise ValueError("old policy logits do not match action support")
            _new_logits, _new_value, q_values = model.forward_with_q(entry.graph.to(device))
            if q_values.shape != logits.shape or not torch.isfinite(q_values).all():
                raise ValueError("old Q output does not match action support")
            old_q_values.append(q_values.detach().clone())
    advantages = compute_counterfactual_advantages(
        returns, old_values, old_logits, tuple(old_q_values), actions, selected,
        update_index=update_index)
    advantages = (advantages - advantages.mean()) / advantages.std(
        unbiased=False).clamp_min(1e-8)
    if not torch.isfinite(advantages).all():
        raise FloatingPointError("nonfinite counterfactual PPO advantages")

    rng = rng or np.random.default_rng()
    optimized: set[int] = set()
    gradient_steps = 0
    maximum_kl = 0.0
    kl_stopped = False
    q_loss_total = 0.0
    q_loss_batches = 0
    q_target_count = 0
    model.train()

    for _epoch in range(epochs):
        order = rng.permutation(len(entries)).tolist()
        for block_start in range(0, len(order), effective_batch):
            if should_stop():
                raise TimeoutError("counterfactual PPO stopped at safety boundary")
            block = order[block_start:block_start + effective_batch]
            optimizer.zero_grad(set_to_none=True)
            block_kls = []
            for micro_start in range(0, len(block), microbatch):
                selected_indices = block[micro_start:micro_start + microbatch]
                graphs = [entries[index].graph for index in selected_indices]
                logits_flat, values, q_flat = model.forward_with_q(
                    batch_v3_state_graphs(graphs).to(device))
                if not (torch.isfinite(logits_flat).all()
                        and torch.isfinite(values).all()
                        and torch.isfinite(q_flat).all()):
                    raise FloatingPointError("nonfinite counterfactual model output")
                offset = 0
                policy_losses, entropies, kls, value_targets = [], [], [], []
                q_errors = []
                for local_index, entry_index in enumerate(selected_indices):
                    entry = entries[entry_index]
                    length = len(entry.action_pairs)
                    current_logits = logits_flat[offset:offset + length]
                    current_q = q_flat[offset:offset + length]
                    if (not 0 <= entry.action < length or
                            current_logits.shape != old_logits[entry_index].shape):
                        raise ValueError("PPO action index outside current support")
                    old_logp = torch.log_softmax(old_logits[entry_index], dim=0)[entry.action]
                    new_logp = torch.log_softmax(current_logits, dim=0)[entry.action]
                    ratio = torch.exp(new_logp - old_logp)
                    advantage = advantages[entry_index]
                    policy_losses.append(-torch.minimum(
                        ratio * advantage,
                        torch.clamp(ratio, 0.8, 1.2) * advantage))
                    entropies.append(torch.distributions.Categorical(
                        logits=current_logits).entropy())
                    old_log_probabilities = torch.log_softmax(
                        old_logits[entry_index], dim=0)
                    new_log_probabilities = torch.log_softmax(current_logits, dim=0)
                    kls.append((old_log_probabilities.exp() *
                                (old_log_probabilities - new_log_probabilities)).sum())
                    value_targets.append(returns[entry_index])

                    q_errors.append((current_q[entry.action] - returns[entry_index]).square())
                    for pair, target in entry.branch_targets:
                        if not math.isfinite(float(target)):
                            raise ValueError("nonfinite paired branch target")
                        matches = [position for position, candidate in
                                   enumerate(entry.action_pairs)
                                   if candidate == tuple(pair)]
                        if len(matches) != 1:
                            raise ValueError("branch target is not uniquely in legal support")
                        q_errors.append((current_q[matches[0]] - float(target)).square())
                    offset += length

                if offset != len(logits_flat):
                    raise ValueError("batched candidate offsets do not close")
                exact_kl = float(torch.stack(kls).mean().detach())
                if not math.isfinite(exact_kl):
                    raise FloatingPointError("nonfinite complete categorical KL")
                maximum_kl = max(maximum_kl, exact_kl)
                block_kls.append(exact_kl)
                if exact_kl > target_kl:
                    kl_stopped = True
                    optimizer.zero_grad(set_to_none=True)
                    break

                q_loss = torch.stack(q_errors).mean()
                value_vector = values.reshape(-1)
                if len(value_vector) != len(selected_indices):
                    raise ValueError("state-value batch count differs from PPO entries")
                value_loss = F.mse_loss(value_vector,
                                        torch.stack(value_targets))
                loss = (torch.stack(policy_losses).mean()
                        + value_coefficient * value_loss
                        - entropy_coefficient * torch.stack(entropies).mean()
                        + q_coefficient * q_loss)
                loss = loss * (len(selected_indices) / len(block))
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite counterfactual PPO loss")
                loss.backward()
                q_loss_total += float(q_loss.detach())
                q_loss_batches += 1
                q_target_count += len(q_errors)

            if kl_stopped:
                break
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                  gradient_norm_clip)
            if not torch.isfinite(norm):
                raise FloatingPointError("nonfinite counterfactual gradient")
            optimizer.step()
            optimized.update(block)
            gradient_steps += 1
        if kl_stopped:
            break

    return {
        "transitions": len(entries),
        "optimized_transitions": len(optimized),
        "optimization_coverage": len(optimized) / len(entries),
        "gradient_steps": gradient_steps,
        "max_complete_categorical_kl": maximum_kl,
        "kl_stopped": kl_stopped,
        "q_loss_mean": q_loss_total / max(1, q_loss_batches),
        "q_target_count": q_target_count,
        "q_advantage_count": int(selected.sum()) if update_index > 10 else 0,
        "arm": arm,
    }
