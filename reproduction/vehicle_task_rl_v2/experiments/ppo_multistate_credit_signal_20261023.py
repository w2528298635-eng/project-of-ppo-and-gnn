"""Four complete-day counterfactual continuations allocated across PPO states.

Only the original path enters the on-policy buffer. This module neither
updates a model nor selects a checkpoint or reads validation/TEST data.
"""

from dataclasses import asdict
import math

import numpy as np
import torch

from experiments import ppo_paired_advantage_20261013 as prior
from experiments.critic_probe.trajectory import REWARD_SCALE
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template
from vehicle_task_rl.env.metrics import compute_metrics


def positions(n_tasks: int) -> tuple[int, ...]:
    if type(n_tasks) is not int or n_tasks < 4:
        raise ValueError("Four distinct positions require at least four tasks")
    result = tuple(n_tasks * quarter // 4 for quarter in range(4))
    if len(set(result)) != 4:
        raise ValueError("Counterfactual positions overlap")
    return result


def _graph(model, day, schema, template, env, observation):
    graph = build_state_graph(day, observation, schema, 5, template=template,
                              action_time_features=True)
    if not np.array_equal(graph.action_pairs, env.feasible_actions()):
        raise ValueError("Unguarded legal action support/order changed")
    with torch.no_grad():
        logits, value = model(graph.to(next(model.parameters()).device))
    logits = logits.reshape(-1)
    if (len(logits) != len(graph.action_pairs)
            or not bool(torch.isfinite(logits).all())
            or not bool(torch.isfinite(value).all())):
        raise FloatingPointError("Nonfinite or malformed policy/value")
    return graph, logits, value


def _certify(day, env, actions, reward, done):
    metrics = asdict(compute_metrics(env))
    if (not done or bool(env.remaining_mask.any())
            or len(actions) != day.n_tasks
            or sorted(pair[1] for pair in actions) != list(range(day.n_tasks))
            or not math.isfinite(reward)
            or not math.isfinite(metrics["total_tardiness"])
            or metrics["total_tardiness"] < 0
            or not math.isfinite(metrics["makespan"])
            or not 0 <= metrics["makespan"] <= 720 + 1e-8
            or env.blocked_candidate_count != 0
            or not math.isclose(-reward * REWARD_SCALE,
                                metrics["total_tardiness"], abs_tol=1e-7)):
        raise ValueError("Incomplete, filtered, >720 or reward-inconsistent branch")
    return {"actions": actions, "total_tardiness": metrics["total_tardiness"],
            "makespan": metrics["makespan"], "reward": reward,
            "complete": True, "filtered_candidates": env.blocked_candidate_count}


def _original(model, day, schema, template, *, seed, buffer, should_stop):
    env = prior._env()
    observation = env.reset(day)
    generator = prior._generator(next(model.parameters()).device, seed)
    actions, checkpoints, reward_total = [], [], 0.
    done = False
    for step in range(day.n_tasks):
        if should_stop():
            raise TimeoutError("Before complete original path")
        graph, logits, value = _graph(model, day, schema, template, env, observation)
        index = int(torch.multinomial(torch.softmax(logits.detach(), 0), 1,
                                      generator=generator).item())
        checkpoint = {"position": step, "action_pairs": graph.action_pairs.copy(),
                      "logits": logits.detach().clone(),
                      "suffix_rng_state": generator.get_state().clone()}
        pair = [int(x) for x in graph.action_pairs[index]]
        log_prob = torch.log_softmax(logits, 0)[index]
        next_observation, reward, done, _ = env.step(index)
        if buffer is not None:
            buffer.add(day, observation, tuple(pair), float(log_prob), float(value),
                       reward, done, graph=graph)
        actions.append(pair)
        checkpoints.append(checkpoint)
        reward_total += reward
        observation = next_observation
    return _certify(day, env, actions, reward_total, done), checkpoints


def _continuation(model, day, schema, template, prefix, forced_pair, checkpoint,
                  *, should_stop):
    position = checkpoint["position"]
    if (type(position) is not int or not 0 <= position < day.n_tasks
            or len(prefix) != position or len(checkpoint["action_pairs"]) == 0):
        raise ValueError("Counterfactual checkpoint/prefix mismatch")
    env = prior._env()
    observation = env.reset(day)
    actions, reward_total, done = [], 0., False
    for pair in prefix:
        if should_stop():
            raise TimeoutError("Before original-prefix replay")
        support = env.feasible_actions()
        matches = np.flatnonzero(np.all(support == np.asarray(pair), axis=1))
        if len(matches) != 1:
            raise ValueError("Original prefix is not legal in replay")
        observation, reward, done, _ = env.step(int(matches[0]))
        actions.append([int(x) for x in pair])
        reward_total += reward
    support = env.feasible_actions()
    if not np.array_equal(support, checkpoint["action_pairs"]):
        raise ValueError("Counterfactual legal action support/order changed")
    matches = np.flatnonzero(np.all(support == np.asarray(forced_pair), axis=1))
    if len(matches) != 1:
        raise ValueError("Forced alternative pair is outside original support")
    observation, reward, done, _ = env.step(int(matches[0]))
    actions.append([int(x) for x in forced_pair])
    reward_total += reward
    generator = prior._generator(next(model.parameters()).device, 0)
    generator.set_state(checkpoint["suffix_rng_state"].clone())
    for _ in range(position + 1, day.n_tasks):
        if should_stop():
            raise TimeoutError("Incomplete alternative continuation")
        graph, logits, _ = _graph(model, day, schema, template, env, observation)
        index = int(torch.multinomial(torch.softmax(logits.detach(), 0), 1,
                                      generator=generator).item())
        pair = [int(x) for x in graph.action_pairs[index]]
        observation, reward, done, _ = env.step(index)
        actions.append(pair)
        reward_total += reward
    return _certify(day, env, actions, reward_total, done)


def rollout(model, day, schema, *, mode: str, seed: int, buffer=None,
            should_stop=lambda: False) -> dict:
    if (mode not in ("first4", "spread4") or type(seed) is not int
            or day.split != DatasetSplit.TRAIN or not day.instance_id.startswith("train-")):
        raise ValueError("Frozen TRAIN-only counterfactual mode required")
    chosen = (0,) if mode == "first4" else positions(day.n_tasks)
    training_mode = model.training
    model.eval()
    try:
        template = build_state_graph_template(day, schema)
        original, checkpoints = _original(model, day, schema, template, seed=seed,
                                           buffer=buffer, should_stop=should_stop)
        branches, credits = [], {}
        for position in chosen:
            checkpoint = checkpoints[position]
            generator = prior._generator(next(model.parameters()).device,
                                         seed + 1000003 + 1009 * position)
            draws = 4 if mode == "first4" else 1
            indices = torch.multinomial(torch.softmax(checkpoint["logits"], 0),
                                        draws, replacement=True, generator=generator)
            local = []
            for index in indices:
                pair = [int(x) for x in checkpoint["action_pairs"][int(index)]]
                branch = _continuation(
                    model, day, schema, template, original["actions"][:position],
                    pair, checkpoint, should_stop=should_stop)
                branch.update(position=position, forced_pair=pair)
                branches.append(branch)
                local.append(branch["total_tardiness"])
            credits[position] = (sum(local) / len(local)
                                 - original["total_tardiness"]) / REWARD_SCALE
        if (len(branches) != 4 or any(not math.isfinite(value)
                                       for value in credits.values())):
            raise ValueError("Exactly four finite complete branches required")
        return {"instance_id": day.instance_id, "scale": day.n_tasks,
                "mode": mode, "complete": True,
                "original_actions": original["actions"],
                "original_tardiness": original["total_tardiness"],
                "original_makespan": original["makespan"],
                "changed_positions": chosen, "raw_credits": credits,
                "branches": branches, "filtered_candidates": 0}
    finally:
        model.train(training_mode)
