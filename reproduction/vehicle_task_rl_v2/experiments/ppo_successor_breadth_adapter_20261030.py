"""Versioned K-bound sampling, cached optimization and pure-greedy evaluation."""

from dataclasses import asdict
import copy
import math

import numpy as np
import torch

from experiments import ppo_paired_advantage_20261013 as prior
from experiments import ppo_fullpool_longrun_20261024 as legacy
from experiments.critic_probe.trajectory import REWARD_SCALE
from experiments.ppo_multistate_credit_signal_20261023 import _certify
from experiments.ppo_progress_kernel_20261009 import ProgressPPO
from vehicle_task_rl.algorithms.ppo import RolloutBuffer
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template


ALLOWED_K = (5, 16)
SEED = 30103001


def _require_k(top_k: int) -> None:
    if type(top_k) is not int or top_k not in ALLOWED_K:
        raise ValueError("Only the frozen successor breadth values 5 and 16 are allowed")


def make_arm(parent, schema, top_k: int, should_stop=lambda: False) -> dict:
    _require_k(top_k)
    model = copy.deepcopy(parent)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
        parameter.grad = None
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
    ppo = ProgressPPO(
        model, optimizer, schema, order_mode="progress_balanced", top_k=top_k,
        clip_ratio=.2, entropy_coefficient=0., value_coefficient=.5,
        max_grad_norm=.5, epochs=4, minibatch_size=32,
        action_time_features=True, target_kl=.02,
        full_buffer_diagnostics=True, should_stop=should_stop)
    return {"model": model, "optimizer": optimizer, "ppo": ppo, "top_k": top_k}


def _original(model, day, schema, *, top_k: int, seed: int, buffer,
              should_stop) -> dict:
    env = prior._env()
    observation = env.reset(day)
    generator = prior._generator(next(model.parameters()).device, seed)
    template = build_state_graph_template(day, schema)
    actions, reward_total, done = [], 0., False
    for _ in range(day.n_tasks):
        if should_stop():
            raise TimeoutError("Before complete on-policy TRAIN day")
        graph = build_state_graph(day, observation, schema, top_k,
                                  template=template, action_time_features=True)
        if not np.array_equal(graph.action_pairs, env.feasible_actions()):
            raise ValueError("Unguarded legal action support/order changed")
        with torch.no_grad():
            logits, value = model(graph.to(next(model.parameters()).device))
        logits = logits.reshape(-1)
        if (len(logits) != len(graph.action_pairs)
                or not bool(torch.isfinite(logits).all())
                or not bool(torch.isfinite(value).all())):
            raise FloatingPointError("Nonfinite or malformed on-policy distribution")
        index = int(torch.multinomial(torch.softmax(logits, 0), 1,
                                      generator=generator).item())
        pair = tuple(int(x) for x in graph.action_pairs[index])
        log_prob = torch.log_softmax(logits, 0)[index]
        next_observation, reward, done, _ = env.step(index)
        buffer.add(day, observation, pair, float(log_prob), float(value),
                   reward, done, graph=graph)
        actions.append(list(pair))
        reward_total += reward
        observation = next_observation
    return _certify(day, env, actions, reward_total, done)


def collect_complete(model, days, schema, indices, *, top_k: int,
                     seed: int, ordinal: int,
                     should_stop=lambda: False) -> tuple[RolloutBuffer, list[dict]]:
    _require_k(top_k)
    if (type(seed) is not int or seed < 0 or type(ordinal) is not int or ordinal < 0
            or not days or not indices
            or any(day.split != DatasetSplit.TRAIN for day in days)
            or any(type(index) is not int or not 0 <= index < len(days)
                   for index in indices)):
        raise ValueError("Complete TRAIN-only on-policy request required")
    buffer, rows = RolloutBuffer(), []
    previous_mode = model.training
    model.eval()
    try:
        for offset, index in enumerate(indices):
            if should_stop():
                raise TimeoutError("Before complete TRAIN trajectory")
            day = days[index]
            original = _original(model, day, schema, top_k=top_k,
                                 seed=seed + 100000 + ordinal + offset,
                                 buffer=buffer, should_stop=should_stop)
            rows.append({"instance_id": day.instance_id, **original})
    finally:
        model.train(previous_mode)
    if (len(buffer) != sum(days[index].n_tasks for index in indices)
            or sum(entry.done for entry in buffer.entries) != len(indices)):
        raise ValueError("Incomplete original on-policy buffer")
    buffer.finish(1., 1.)
    if (not np.isfinite(buffer.advantages).all()
            or not np.isfinite(buffer.returns).all()):
        raise FloatingPointError("Nonfinite MC advantage or return")
    return buffer, rows


def _cached_k_matches(buffer: RolloutBuffer, schema, top_k: int) -> bool:
    """Fail closed if cached graphs would override the optimizer's chosen K."""
    templates = {}
    for entry in buffer.entries:
        graph = entry.graph
        if graph is None:
            raise ValueError("PPO buffer graph must be cached at collection")
        identity = entry.instance.instance_id
        if identity not in templates:
            templates[identity] = build_state_graph_template(entry.instance, schema)
        remaining = np.flatnonzero(entry.observation.remaining_mask)
        remaining_set = set(int(index) for index in remaining)
        expected_edges = sum(
            min(top_k, sum(target in remaining_set
                           for target in templates[identity].successor_order[source]))
            for source in remaining_set)
        if (graph.successor_index.shape[1] != expected_edges
                or graph.successor_attr.shape[0] != expected_edges
                or graph.candidate_index.shape[1] != len(graph.action_pairs)):
            raise ValueError("Cached graph successor breadth differs from optimizer")
    return True


def run_update(arm_state, training, schema, indices, *, top_k: int,
               seed: int, update: int, should_stop) -> dict:
    _require_k(top_k)
    if (arm_state.get("top_k") != top_k
            or arm_state["ppo"].top_k != top_k
            or type(update) is not int or not 1 <= update <= 100):
        raise ValueError("Frozen arm breadth or update differs")
    indices = tuple(indices)
    buffer, rows = collect_complete(
        arm_state["model"], training, schema, indices, top_k=top_k,
        seed=seed, ordinal=(update - 1) * 16, should_stop=should_stop)
    legacy.validate_original_rows(
        rows, [training[index].instance_id for index in indices],
        [training[index].n_tasks for index in indices])
    _cached_k_matches(buffer, schema, top_k)
    if should_stop():
        raise TimeoutError("Before PPO optimizer update")
    optimization = arm_state["ppo"].update(buffer)
    if (not optimization or any(type(value) not in (int, float)
                                or not math.isfinite(value)
                                for value in optimization.values())
            or optimization.get("optimized_transitions", 0) <= 0
            or not 0 < optimization.get("optimization_coverage", 0) <= 1
            or optimization.get("full_buffer_diagnostics_complete") != 1
            or not legacy._finite66(arm_state["model"].state_dict())):
        raise ValueError("Incomplete or nonfinite PPO optimizer update")
    return {"update": update, "complete_episodes": len(indices),
            "transitions": len(buffer), "rows": rows,
            "optimization": optimization, "top_k": top_k}


def evaluate(model, days, schema, *, top_k: int,
             should_stop=lambda: False) -> dict:
    _require_k(top_k)
    if not days or any(day.split == DatasetSplit.TEST for day in days):
        raise ValueError("Only TRAIN/VAL pure-greedy endpoints allowed")
    previous_mode = model.training
    model.eval()
    rows = []
    try:
        for day in days:
            env = prior._env()
            observation = env.reset(day)
            template = build_state_graph_template(day, schema)
            actions, total, done, initial_edges = [], 0., False, None
            for _ in range(day.n_tasks):
                if should_stop():
                    raise TimeoutError("Incomplete greedy evaluation")
                graph = build_state_graph(day, observation, schema, top_k,
                                          template=template, action_time_features=True)
                if initial_edges is None:
                    initial_edges = int(graph.successor_index.shape[1])
                if not np.array_equal(graph.action_pairs, env.feasible_actions()):
                    raise ValueError("Unguarded evaluation support changed")
                with torch.no_grad():
                    output = model.act(graph.to(next(model.parameters()).device),
                                       deterministic=True)
                observation, reward, done, _ = env.step(output.action_index)
                total += reward
                actions.append(list(output.action_pair))
            metrics = asdict(compute_metrics(env))
            if (not done or env.remaining_mask.any()
                    or metrics["makespan"] > 720 + 1e-8
                    or len(actions) != day.n_tasks
                    or sorted(pair[1] for pair in actions) != list(range(day.n_tasks))
                    or env.blocked_candidate_count != 0
                    or not math.isclose(-total * REWARD_SCALE,
                                        metrics["total_tardiness"], abs_tol=1e-7)):
                raise ValueError("Greedy endpoint incomplete, >720 or inconsistent")
            rows.append({"instance_id": day.instance_id, **metrics,
                         "actions": actions, "complete": True,
                         "blocked_candidate_count": env.blocked_candidate_count,
                         "initial_successor_edges": initial_edges})
        return {"days": rows,
                "total_tardiness": sum(row["total_tardiness"] for row in rows)}
    finally:
        model.train(previous_mode)
