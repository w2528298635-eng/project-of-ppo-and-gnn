"""Deterministic scarcity-state selector for paired continuation rollouts.

This module only selects an eligible state/action pair from information that is
visible at the current state.  It does not inspect realized tardiness or future
schedule outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from vehicle_task_rl.domain import DailyInstance
from vehicle_task_rl.env.scheduling import SchedulingObservation, VehicleTaskEnv
from vehicle_task_rl.rebuild.v3_graph import (
    V3GraphSchema,
    build_state_graph_template,
    build_v3_state_graph,
)


@dataclass(frozen=True, slots=True)
class BranchSpec:
    """A frozen pair of legal vehicle choices for one flexible task."""

    step_index: int
    task_index: int
    high_vehicle_index: int
    low_vehicle_index: int
    flexible_task_id: str
    restricted_task_id: str | None
    action_pairs: tuple[tuple[int, int], tuple[int, int]]


@dataclass(frozen=True, slots=True)
class BranchTrajectory:
    """One complete frozen-policy continuation after a forced first action."""

    action_pairs: tuple[tuple[int, int], ...]
    rewards: tuple[float, ...]
    reward_sum: float
    suffix_reward_sum: float
    total_tardiness_min: float
    suffix_tardiness_min: float
    max_completion_min: float
    completed: bool
    within_720: bool


@dataclass(frozen=True, slots=True)
class PairReceipt:
    """Paired complete continuations; >720 paths are retained, not filtered."""

    instance_id: str
    spec: BranchSpec
    rng_state: int
    repeats: int
    high_continuations: tuple[BranchTrajectory, ...]
    low_continuations: tuple[BranchTrajectory, ...]


def select_branch_spec(
    day: DailyInstance,
    observation: SchedulingObservation,
    legal_action_pairs: np.ndarray,
    *,
    step_index: int,
    max_due_gap_min: float = 90.0,
) -> BranchSpec | None:
    """Select one scarcity contrast from the current state's legal actions.

    The flexible task must have at least two live legal vehicles.  The paired
    restricted task must require the same category, have one or two live legal
    vehicles, and be within ``max_due_gap_min`` of the flexible task's due
    time.  A high vehicle can execute both tasks; a low vehicle can execute
    only the flexible task.  The result is chosen by a fixed observable-only
    ordering so realized outcomes cannot affect selection.
    """

    if step_index < 0:
        raise ValueError("step_index must be non-negative")
    if not np.isfinite(max_due_gap_min) or max_due_gap_min < 0:
        raise ValueError("max_due_gap_min must be finite and non-negative")
    pairs = np.asarray(legal_action_pairs)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("legal_action_pairs must have shape (n, 2)")

    live = {
        (int(vehicle_index), int(task_index))
        for vehicle_index, task_index in pairs.tolist()
    }
    # Intersect with the observation's remaining-task mask to fail closed if a
    # stale action list is accidentally supplied by a caller.
    remaining = np.asarray(observation.remaining_mask, dtype=np.bool_)
    if remaining.shape != (day.n_tasks,):
        raise ValueError("observation task mask does not match the day")
    live = {
        (vehicle_index, task_index)
        for vehicle_index, task_index in live
        if (0 <= vehicle_index < len(day.vehicles)
            and 0 <= task_index < day.n_tasks
            and remaining[task_index])
    }

    legal_by_task: dict[int, list[int]] = {}
    for vehicle_index, task_index in live:
        legal_by_task.setdefault(task_index, []).append(vehicle_index)
    for vehicles in legal_by_task.values():
        vehicles.sort(key=lambda index: (day.vehicles[index].tonnage,
                                         day.vehicles[index].vehicle_id, index))

    choices: list[tuple[tuple[float, str, str, str, str], BranchSpec]] = []
    for flexible_index, flexible in enumerate(day.tasks):
        flexible_vehicles = legal_by_task.get(flexible_index, [])
        if len(flexible_vehicles) < 2:
            continue
        for restricted_index, restricted in enumerate(day.tasks):
            if restricted_index == flexible_index:
                continue
            if (restricted.required_category != flexible.required_category
                    or abs(float(restricted.due_min) - float(flexible.due_min))
                    > max_due_gap_min):
                continue
            restricted_vehicles = legal_by_task.get(restricted_index, [])
            if not 1 <= len(restricted_vehicles) <= 2:
                continue

            restricted_set = set(restricted_vehicles)
            high_candidates = [index for index in flexible_vehicles
                               if index in restricted_set]
            low_candidates = [index for index in flexible_vehicles
                              if index not in restricted_set]
            if not high_candidates or not low_candidates:
                continue

            # Highest-tonnage common vehicle and lowest-tonnage vehicle that
            # loses eligibility on the restricted task; IDs settle ties.
            high_index = max(
                high_candidates,
                key=lambda index: (day.vehicles[index].tonnage,
                                   day.vehicles[index].vehicle_id, -index),
            )
            low_index = min(
                low_candidates,
                key=lambda index: (day.vehicles[index].tonnage,
                                   day.vehicles[index].vehicle_id, index),
            )
            spec = BranchSpec(
                step_index=step_index,
                task_index=flexible_index,
                high_vehicle_index=high_index,
                low_vehicle_index=low_index,
                flexible_task_id=flexible.task_id,
                restricted_task_id=restricted.task_id,
                action_pairs=((high_index, flexible_index),
                              (low_index, flexible_index)),
            )
            key = (float(restricted.due_min), restricted.task_id,
                   flexible.task_id, day.vehicles[high_index].vehicle_id,
                   day.vehicles[low_index].vehicle_id)
            choices.append((key, spec))

    if not choices:
        return None
    return min(choices, key=lambda item: item[0])[1]


def select_random_flexible_spec(day: DailyInstance, path_states, *,
                               rng: np.random.Generator) -> BranchSpec | None:
    """Choose one uniformly sampled flexible state/task for matched control D.

    Candidates are only states and legal actions from the original sampled
    path.  C's gate must be checked by the caller first; this function itself
    does not use any schedule outcome or post-branch information.
    """

    candidates = []
    for step_index, observation, legal_action_pairs in path_states:
        if step_index < 0:
            raise ValueError("path state step index must be non-negative")
        pairs = np.asarray(legal_action_pairs)
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError("path state actions must have shape (n, 2)")
        remaining = np.asarray(observation.remaining_mask, dtype=np.bool_)
        if remaining.shape != (day.n_tasks,):
            raise ValueError("path state mask does not match the day")
        by_task: dict[int, list[int]] = {}
        for vehicle_index, task_index in pairs.tolist():
            vehicle_index, task_index = int(vehicle_index), int(task_index)
            if (0 <= vehicle_index < len(day.vehicles)
                    and 0 <= task_index < day.n_tasks
                    and remaining[task_index]):
                by_task.setdefault(task_index, []).append(vehicle_index)
        for task_index, vehicles in by_task.items():
            unique_vehicles = sorted(set(vehicles), key=lambda index: (
                day.vehicles[index].tonnage,
                day.vehicles[index].vehicle_id, index))
            if len(unique_vehicles) >= 2:
                candidates.append((int(step_index), task_index, unique_vehicles))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], day.tasks[item[1]].task_id))
    choice = candidates[int(rng.integers(0, len(candidates)))]
    step_index, task_index, vehicles = choice
    low_index = vehicles[0]
    high_index = vehicles[-1]
    return BranchSpec(
        step_index=step_index,
        task_index=task_index,
        high_vehicle_index=high_index,
        low_vehicle_index=low_index,
        flexible_task_id=day.tasks[task_index].task_id,
        restricted_task_id=None,
        action_pairs=((high_index, task_index), (low_index, task_index)),
    )


def rollout_pair(
    model,
    day: DailyInstance,
    prefix,
    spec: BranchSpec,
    rng_state: int,
    *,
    repeats: int = 2,
    schema: V3GraphSchema,
    device: str | torch.device,
) -> PairReceipt:
    """Replay an identical prefix, force H/L once, then continue the frozen actor.

    A fresh environment is used for each arm/repeat.  The same RNG seed is used
    for the matched high/low continuation of a repeat (common random numbers).
    ``prefix`` is a sequence of ``(vehicle_index, task_index)`` actions.  A day
    that finishes after the forced action is still recorded as a full path;
    completion beyond 720 minutes is reported rather than dropped.
    """

    prefix_pairs = tuple((int(pair[0]), int(pair[1])) for pair in prefix)
    if not isinstance(rng_state, (int, np.integer)) or int(rng_state) < 0:
        raise ValueError("rng_state must be a non-negative integer seed")
    if repeats < 1 or spec.step_index != len(prefix_pairs):
        raise ValueError("invalid repeat count or branch prefix length")
    if (spec.task_index < 0 or spec.task_index >= day.n_tasks
            or len(set(spec.action_pairs)) != 2):
        raise ValueError("branch specification is invalid for this day")
    if (any(not math.isfinite(float(task.due_min)) for task in day.tasks)
            or not day.tasks):
        raise ValueError("day contains invalid task due times")

    def one_continuation(forced_pair: tuple[int, int], seed: int):
        env = VehicleTaskEnv(balance_lambda=0.0, reward_scale_min=720.0,
                             day_horizon_min=None)
        observation = env.reset(day)
        template = build_state_graph_template(day, schema.base)
        action_pairs: list[tuple[int, int]] = []
        rewards: list[float] = []
        suffix_rewards: list[float] = []
        total_tardiness = 0.0
        suffix_tardiness = 0.0
        max_completion = 0.0
        done = False

        # Deterministically replay the original prefix and reject stale or
        # impossible actions rather than silently remapping action indices.
        for pair in prefix_pairs:
            legal = env.feasible_actions()
            matches = np.flatnonzero(np.all(legal == np.asarray(pair), axis=1))
            if len(matches) != 1:
                raise ValueError("prefix action is not uniquely legal at replay")
            observation, reward, done, info = env.step(int(matches[0]))
            action_pairs.append(pair)
            rewards.append(float(reward))
            total_tardiness += float(info["tardiness_min"])
            max_completion = max(max_completion, float(info["completion_min"]))
            if done:
                raise ValueError("prefix ends the day before the branch state")

        generator = torch.Generator(device=torch.device(device))
        generator.manual_seed(int(seed) % (2**63 - 1))
        model.eval()
        with torch.no_grad():
            for step_index in range(len(prefix_pairs), day.n_tasks):
                graph = build_v3_state_graph(day, observation, schema,
                                             template=template)
                legal = env.feasible_actions()
                if not np.array_equal(graph.base.action_pairs, legal):
                    raise ValueError("graph and environment action support differ")
                if step_index == spec.step_index:
                    chosen_pair = forced_pair
                    matches = np.flatnonzero(np.all(
                        legal == np.asarray(chosen_pair), axis=1))
                    if len(matches) != 1:
                        raise ValueError("forced branch action is not uniquely legal")
                    action_index = int(matches[0])
                else:
                    logits, value = model(graph.to(device))
                    if not torch.isfinite(logits).all() or not torch.isfinite(value).all():
                        raise FloatingPointError("nonfinite frozen actor output")
                    probabilities = torch.softmax(logits, dim=0)
                    action_index = int(torch.multinomial(
                        probabilities, 1, generator=generator).item())
                    chosen_pair = tuple(map(int, legal[action_index]))

                observation, reward, done, info = env.step(action_index)
                action_pairs.append(chosen_pair)
                rewards.append(float(reward))
                suffix_rewards.append(float(reward))
                total_tardiness += float(info["tardiness_min"])
                suffix_tardiness += float(info["tardiness_min"])
                max_completion = max(max_completion,
                                     float(info["completion_min"]))

        reward_sum = float(sum(rewards))
        suffix_reward_sum = float(sum(suffix_rewards))
        if (not done or len(action_pairs) != day.n_tasks
                or not math.isfinite(total_tardiness)
                or not math.isfinite(suffix_tardiness)
                or not math.isfinite(max_completion)
                or not math.isclose(-reward_sum * 720.0, total_tardiness,
                                    abs_tol=1e-6)
                or not math.isclose(-suffix_reward_sum * 720.0, suffix_tardiness,
                                    abs_tol=1e-6)):
            raise ValueError("branch continuation is incomplete or reward-inconsistent")
        return BranchTrajectory(
            action_pairs=tuple(action_pairs),
            rewards=tuple(rewards),
            reward_sum=reward_sum,
            suffix_reward_sum=suffix_reward_sum,
            total_tardiness_min=total_tardiness,
            suffix_tardiness_min=suffix_tardiness,
            max_completion_min=max_completion,
            completed=True,
            within_720=max_completion <= 720.0,
        )

    high, low = [], []
    for repeat in range(repeats):
        seed = int(rng_state) + repeat
        high.append(one_continuation(spec.action_pairs[0], seed))
        low.append(one_continuation(spec.action_pairs[1], seed))
    return PairReceipt(day.instance_id, spec, int(rng_state), repeats,
                       tuple(high), tuple(low))
