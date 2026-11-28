"""Matched BC4 PPO arms differing only in counterfactual credit positions."""

import copy
import time

import numpy as np
import torch

from experiments.curriculum_probe_20261007 import validate_optimization
from experiments.ppo_first_multi_alt_ab_kernel_20261021 import (
    FirstCreditPPO, normalize_first_credit)
from experiments.ppo_multistate_credit_signal_20261023 import rollout
from experiments.ppo_paired_advantage_run_20261013 import evaluate_unguarded
from experiments.rollout_batch_probe_20261008 import _seed_owned
from vehicle_task_rl.algorithms.ppo import RolloutBuffer, compute_gae
from vehicle_task_rl.domain import DatasetSplit


NAMES = ("first4", "spread4")
SEED = 23102301


def episode_plan(bank, seed: int) -> tuple[int, ...]:
    expected = [f"train-{scale}-{index:03d}" for scale in (60, 80, 100)
                for index in range(4)]
    if (seed != SEED or len(bank) != 12
            or [day.instance_id for day in bank] != expected
            or any(day.split != DatasetSplit.TRAIN
                   or day.n_tasks != int(day.instance_id.split("-")[1])
                   for day in bank)):
        raise ValueError("Only the frozen twelve TRAIN days and seed may train")
    generator = np.random.default_rng(seed)
    return tuple(int(index) for _ in range(2)
                 for index in generator.permutation(12) for _repeat in range(4))


def collect_days(model, bank, schema, indices, *, seed: int, ordinal: int,
                 arm: str, should_stop=lambda: False):
    if (arm not in NAMES or type(seed) is not int or type(ordinal) is not int
            or not indices or any(type(index) is not int or not 0 <= index < len(bank)
                                  for index in indices)):
        raise ValueError("Valid complete TRAIN indices and arm required")
    buffer, rows, changed = RolloutBuffer(), [], []
    position = 0
    for offset, index in enumerate(indices):
        if should_stop():
            raise TimeoutError("Before complete TRAIN trajectory")
        day = bank[index]
        row = rollout(model, day, schema, mode=arm,
                      seed=seed + 100000 + ordinal + offset,
                      buffer=buffer, should_stop=should_stop)
        if (row["instance_id"] != day.instance_id or not row["complete"]
                or len(row["branches"]) != 4
                or len(row["original_actions"]) != day.n_tasks):
            raise ValueError("Incomplete on-policy or counterfactual day")
        changed.extend(position + checkpoint for checkpoint in row["changed_positions"])
        rows.append(row)
        position += day.n_tasks
    if (len(buffer) != position or sum(entry.done for entry in buffer.entries) != len(indices)
            or len(changed) != len(indices) * (1 if arm == "first4" else 4)):
        raise ValueError("Incomplete original on-policy buffer")
    buffer.finish(1., 1.)
    original, returns = compute_gae(
        np.asarray([entry.reward for entry in buffer.entries]),
        np.asarray([entry.old_value for entry in buffer.entries]),
        np.asarray([entry.done for entry in buffer.entries]), 1., 1.)
    if (not np.array_equal(buffer.advantages, original)
            or not np.array_equal(buffer.returns, returns)):
        raise ValueError("Original MC critic targets changed")
    buffer.mc_advantages = original.copy()
    buffer.first_indices = tuple(changed)
    position = 0
    for index, row in zip(indices, rows):
        for checkpoint in row["changed_positions"]:
            buffer.advantages[position + checkpoint] = row["raw_credits"][checkpoint]
        position += bank[index].n_tasks
    later = np.ones(len(buffer), dtype=bool)
    later[list(buffer.first_indices)] = False
    if (not np.array_equal(buffer.advantages[later], original[later])
            or not np.array_equal(buffer.returns, returns)
            or not np.isfinite(buffer.advantages).all()
            or not np.isfinite(buffer.returns).all()):
        raise ValueError("Unchanged actor targets or critic returns differ")
    return buffer, rows


def make_arms(parent, schema, should_stop=lambda: False) -> dict:
    arms = {}
    for name in NAMES:
        model = copy.deepcopy(parent)
        for parameter in model.parameters():
            parameter.requires_grad_(True)
            parameter.grad = None
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
        ppo = FirstCreditPPO(model, optimizer, schema, order_mode="random", top_k=5,
                             clip_ratio=.2, entropy_coefficient=.01,
                             value_coefficient=.5, max_grad_norm=.5, epochs=4,
                             minibatch_size=32, action_time_features=True,
                             target_kl=.02, full_buffer_diagnostics=True,
                             should_stop=should_stop)
        arms[name] = {"model": model, "optimizer": optimizer, "ppo": ppo,
                      "counts": [0] * 12}
    return arms


def train_block(arms, bank, schema, indices, *, seed: int, ordinal: int,
                should_stop=lambda: False) -> dict:
    if (seed != SEED or set(arms) != set(NAMES) or len(bank) != 12
            or type(ordinal) is not int or ordinal not in range(0, 96, 16)
            or len(indices) != 16
            or any(type(index) is not int or not 0 <= index < 12 for index in indices)
            or any(len(set(indices[offset:offset + 4])) != 1
                   for offset in range(0, 16, 4))
            or len({indices[offset] for offset in range(0, 16, 4)}) != 4
            or tuple(indices) != episode_plan(bank, seed)[ordinal:ordinal + 16]):
        raise ValueError("Only the frozen paired four-day block may train")
    saved = {name: (copy.deepcopy(arm["model"].state_dict()),
                    copy.deepcopy(arm["optimizer"].state_dict()),
                    list(arm["counts"]), arm["model"].training)
             for name, arm in arms.items()}
    devices = sorted({int(next(arm["model"].parameters()).device.index or 0)
                      for arm in arms.values()
                      if next(arm["model"].parameters()).is_cuda})
    try:
        with torch.random.fork_rng(devices=devices):
            result = {}
            for name in NAMES:
                if should_stop():
                    raise TimeoutError("Before matched arm collection")
                started = time.perf_counter()
                arm = arms[name]
                buffer, rows = collect_days(
                    arm["model"], bank, schema, indices, seed=seed,
                    ordinal=ordinal, arm=name, should_stop=should_stop)
                _seed_owned(arm["model"], seed + 1000000 + ordinal)
                arm["model"].train()
                stats = arm["ppo"].update(buffer)
                if should_stop():
                    raise TimeoutError("Interrupted matched PPO update")
                validate_optimization(stats, arm["model"], len(buffer))
                for index in indices:
                    arm["counts"][index] += 1
                result[name] = {"rows": rows, "optimization": stats,
                                "counts": list(arm["counts"]),
                                "transitions": len(buffer),
                                "counterfactual_branches": 4 * len(rows),
                                "compute_seconds": time.perf_counter() - started}
            if arms[NAMES[0]]["counts"] != arms[NAMES[1]]["counts"]:
                raise ValueError("Matched exposure diverged")
            return result
    except BaseException:
        for name, arm in arms.items():
            weights, optimizer, counts, mode = saved[name]
            arm["model"].load_state_dict(weights, strict=True)
            arm["optimizer"].load_state_dict(optimizer)
            arm["optimizer"].zero_grad(set_to_none=True)
            arm["counts"] = counts
            arm["model"].train(mode)
        raise


def evaluate_endpoints(parent, arms, training, validation, schema,
                       should_stop=lambda: False) -> dict:
    expected_train = [f"train-{scale}-{index:03d}"
                      for scale in (60, 80, 100) for index in range(4)]
    expected_validation = [f"validation-{scale}-{index:03d}"
                           for scale in (60, 80, 100) for index in range(15)]
    if (set(arms) != set(NAMES) or [day.instance_id for day in training] != expected_train
            or [day.instance_id for day in validation] != expected_validation
            or any(day.split != DatasetSplit.TRAIN for day in training)
            or any(day.split != DatasetSplit.VALIDATION for day in validation)):
        raise ValueError("Only fixed disjoint TRAIN12 and validation45 endpoints")
    models = {"initial": parent, **{name: arms[name]["model"] for name in NAMES}}
    endpoints = {name: {"train": evaluate_unguarded(model, training, schema, should_stop),
                        "validation": evaluate_unguarded(model, validation, schema,
                                                          should_stop)}
                 for name, model in models.items()}
    return {"initial": endpoints.pop("initial"), "arms": endpoints}
