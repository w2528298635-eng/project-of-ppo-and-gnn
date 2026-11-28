"""Small-case, pure-model PPO learning probe; exact references never enter gradients."""

from dataclasses import dataclass
import math

import numpy as np
import torch

from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.rebuild.v3_graph import V3StateGraph, V3GraphSchema, build_v3_state_graph, batch_v3_state_graphs


@dataclass(frozen=True, slots=True)
class MicroEntry:
    graph: V3StateGraph
    action: int
    old_logits: torch.Tensor
    old_value: float
    reward: float
    done: bool


def episode_returns(rewards: np.ndarray, dones: np.ndarray) -> np.ndarray:
    rewards = np.asarray(rewards, dtype=np.float64)
    dones = np.asarray(dones, dtype=np.bool_)
    if rewards.shape != dones.shape or rewards.ndim != 1:
        raise ValueError("reward and terminal vectors differ")
    result = np.empty_like(rewards)
    carry = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        carry = rewards[index] + (0.0 if dones[index] else carry)
        result[index] = carry
    return result


def categorical_kl(old_logits: torch.Tensor, new_logits: torch.Tensor) -> torch.Tensor:
    if old_logits.shape != new_logits.shape or old_logits.ndim != 1:
        raise ValueError("categorical support differs")
    old_log = torch.log_softmax(old_logits, dim=0)
    new_log = torch.log_softmax(new_logits, dim=0)
    return (old_log.exp() * (old_log - new_log)).sum()


def collect_micro_rollout(model, days, schema: V3GraphSchema, *, repeats: int,
                          rng: np.random.Generator, device: str, should_stop):
    if not days or repeats < 1:
        raise ValueError("micro rollout requires days and repeats")
    order = [day for day in days for _ in range(repeats)]
    rng.shuffle(order)
    entries, day_tardiness = [], []
    model.eval()
    with torch.no_grad():
        for day in order:
            if should_stop():
                raise TimeoutError("Stage C safety tail reached in rollout")
            env = VehicleTaskEnv(balance_lambda=0.0, reward_scale_min=720.,
                                 day_horizon_min=None)
            observation = env.reset(day)
            total = 0.0
            for _ in range(day.n_tasks):
                graph = build_v3_state_graph(day, observation, schema)
                if not np.array_equal(graph.base.action_pairs, env.feasible_actions()):
                    raise ValueError("micro graph action support differs from physical environment")
                logits, value = model(graph.to(device))
                if not torch.isfinite(logits).all() or not torch.isfinite(value):
                    raise FloatingPointError("nonfinite micro rollout model output")
                action = int(torch.distributions.Categorical(logits=logits).sample().item())
                next_observation, reward, done, information = env.step(action)
                total += float(information["tardiness_min"])
                if information["completion_min"] > 720.:
                    raise ValueError("micro day exceeded 720-minute physical horizon")
                entries.append(MicroEntry(graph, action, logits.detach().cpu().float(),
                                          float(value), reward, done))
                observation = next_observation
            if not done or not math.isclose(total, -sum(e.reward for e in entries[-day.n_tasks:]) * 720,
                                            abs_tol=1e-7):
                raise ValueError("micro rollout terminal reward differs from tardiness")
            day_tardiness.append(total)
    return entries, day_tardiness


def micro_ppo_update(model, optimizer, entries: list[MicroEntry], *, epochs: int,
                     microbatch: int, effective_batch: int, target_kl: float,
                     rng: np.random.Generator | None = None, should_stop=lambda: False):
    if not entries:
        raise ValueError("empty micro rollout")
    if (epochs < 1 or microbatch < 1 or effective_batch < microbatch or
            effective_batch % microbatch or target_kl <= 0):
        raise ValueError("invalid frozen micro PPO configuration")
    if not entries[-1].done or any(not entries[i - 1].done and i == 0 for i in range(len(entries))):
        raise ValueError("incomplete micro PPO episode")
    device = next(model.parameters()).device
    rewards = np.array([entry.reward for entry in entries])
    dones = np.array([entry.done for entry in entries])
    returns = torch.tensor(episode_returns(rewards, dones), dtype=torch.float32, device=device)
    values = torch.tensor([entry.old_value for entry in entries], dtype=torch.float32, device=device)
    advantages = returns - values
    advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
    if not torch.isfinite(advantages).all():
        raise FloatingPointError("nonfinite micro advantage")
    rng = rng or np.random.default_rng()
    optimized = set()
    gradient_steps = 0
    max_full_kl = 0.0
    kl_stopped = False
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(entries)).tolist()
        for block_start in range(0, len(order), effective_batch):
            if should_stop():
                raise TimeoutError("Stage C safety tail reached in PPO update")
            block = order[block_start:block_start + effective_batch]
            optimizer.zero_grad(set_to_none=True)
            block_kl = 0.0
            for micro_start in range(0, len(block), microbatch):
                selected = block[micro_start:micro_start + microbatch]
                graphs = [entries[i].graph for i in selected]
                logits, predicted = model(batch_v3_state_graphs(graphs).to(device))
                predicted = predicted.reshape(-1)
                offset = 0
                policy_losses, entropies, kls = [], [], []
                for local, index in enumerate(selected):
                    entry = entries[index]
                    length = len(entry.old_logits)
                    current = logits[offset:offset + length]
                    original = entry.old_logits.to(device)
                    if not torch.isfinite(current).all():
                        raise FloatingPointError("nonfinite micro policy logits")
                    old_logp = torch.log_softmax(original, dim=0)[entry.action]
                    new_logp = torch.log_softmax(current, dim=0)[entry.action]
                    ratio = torch.exp(new_logp - old_logp)
                    advantage = advantages[index]
                    policy_losses.append(-torch.minimum(ratio * advantage,
                        torch.clamp(ratio, .8, 1.2) * advantage))
                    entropies.append(torch.distributions.Categorical(logits=current).entropy())
                    kls.append(categorical_kl(original, current).detach())
                    offset += length
                exact_kl = float(torch.stack(kls).mean())
                block_kl = max(block_kl, exact_kl)
                max_full_kl = max(max_full_kl, exact_kl)
                if not math.isfinite(exact_kl):
                    raise FloatingPointError("nonfinite complete categorical KL")
                if exact_kl > target_kl:
                    kl_stopped = True
                    optimizer.zero_grad(set_to_none=True)
                    break
                loss = (torch.stack(policy_losses).mean() +
                        .5 * torch.nn.functional.mse_loss(predicted, returns[selected]) -
                        .01 * torch.stack(entropies).mean()) * (len(selected) / len(block))
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite micro PPO loss")
                loss.backward()
            if kl_stopped:
                break
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
            if not torch.isfinite(norm):
                raise FloatingPointError("nonfinite micro PPO gradient")
            optimizer.step()
            optimized.update(block)
            gradient_steps += 1
        if kl_stopped:
            break
    return {"transitions": len(entries), "unique_optimized": len(optimized),
            "optimization_coverage": len(optimized) / len(entries),
            "gradient_steps": gradient_steps, "max_complete_categorical_kl": max_full_kl,
            "kl_stopped": kl_stopped}


def greedy_micro_eval(model, days, schema: V3GraphSchema, *, device: str,
                      should_stop=lambda: False):
    results = {}
    model.eval()
    with torch.no_grad():
        for day in days:
            if should_stop():
                raise TimeoutError("Stage C safety tail reached in micro evaluation")
            env = VehicleTaskEnv(balance_lambda=0., reward_scale_min=720., day_horizon_min=None)
            observation = env.reset(day)
            total, final_completion = 0., 0.
            for _ in range(day.n_tasks):
                graph = build_v3_state_graph(day, observation, schema)
                logits, _ = model(graph.to(device))
                action = int(logits.argmax().item())
                observation, reward, done, information = env.step(action)
                total += information["tardiness_min"]
                final_completion = max(final_completion, information["completion_min"])
            if not done or not math.isfinite(total):
                raise ValueError("incomplete or nonfinite micro evaluation")
            results[day.instance_id] = {"tardiness_min": total,
                                        "max_completion_min": final_completion,
                                        "within_720": final_completion <= 720.}
    return results
