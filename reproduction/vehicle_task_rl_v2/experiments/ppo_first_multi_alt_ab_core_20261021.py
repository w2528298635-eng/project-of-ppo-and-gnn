"""Matched one-seed PPO core; only treatment's first actor advantage differs."""

import copy
import time

import numpy as np
import torch

from experiments.curriculum_probe_20261007 import validate_optimization
from experiments.ppo_first_multi_alt_run_20261017 import collect_days as _collect_days
from experiments.ppo_first_multi_alt_ab_kernel_20261021 import FirstCreditPPO
from experiments.ppo_paired_advantage_run_20261013 import evaluate_unguarded
from experiments.ppo_progress_kernel_20261009 import ProgressPPO
from experiments.rollout_batch_probe_20261008 import _seed_owned
from vehicle_task_rl.algorithms.ppo import compute_gae
from vehicle_task_rl.domain import DatasetSplit


NAMES = ("control", "treatment")
SEED = 17101701


def collect_days(model, bank, schema, indices=None, *, seed, ordinal, arm,
                 should_stop=lambda: False):
    """Retain exact unmodified MC targets before the treatment's first overwrite."""
    if indices is None:
        indices = tuple(range(len(bank)))
    buffer, rows = _collect_days(model, bank, schema, indices, seed=seed,
                                 ordinal=ordinal, arm=arm, should_stop=should_stop)
    original, returns = compute_gae(
        np.asarray([entry.reward for entry in buffer.entries]),
        np.asarray([entry.old_value for entry in buffer.entries]),
        np.asarray([entry.done for entry in buffer.entries]), 1., 1.)
    first_indices = tuple(sum(bank[index].n_tasks for index in indices[:offset])
                          for offset in range(len(indices)))
    later = np.ones(len(buffer), dtype=bool)
    later[list(first_indices)] = False
    if (not np.array_equal(returns, buffer.returns)
            or not np.array_equal(buffer.advantages[later], original[later])
            or any(buffer.advantages[position] != rows[offset]["raw_advantage"]
                   for offset, position in enumerate(first_indices) if arm == "treatment")
            or (arm == "control" and not np.array_equal(buffer.advantages, original))):
        raise ValueError("Critic returns or later actor targets changed from original MC")
    buffer.mc_advantages = original
    buffer.first_indices = first_indices
    return buffer, rows


def episode_plan(bank, seed: int) -> tuple[int, ...]:
    expected = [f"train-{scale}-{index:03d}" for scale in (60, 80, 100)
                for index in range(4)]
    if (seed != SEED or len(bank) != 12
            or [day.instance_id for day in bank] != expected
            or any(day.split != DatasetSplit.TRAIN or day.n_tasks != int(day.instance_id.split("-")[1])
                   for day in bank)):
        raise ValueError("Only the frozen twelve TRAIN days and seed may be planned")
    generator = np.random.default_rng(seed)
    return tuple(int(index) for _ in range(2)
                 for index in generator.permutation(12) for _repeat in range(4))


def make_arms(parent, schema, should_stop=lambda: False) -> dict:
    arms = {}
    for name in NAMES:
        model = copy.deepcopy(parent)
        for parameter in model.parameters():
            parameter.requires_grad_(True)
            parameter.grad = None
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
        ppo_class = ProgressPPO if name == "control" else FirstCreditPPO
        ppo = ppo_class(model, optimizer, schema, order_mode="random", top_k=5,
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
            or len(indices) != 16 or any(type(index) is not int or not 0 <= index < 12
                                         for index in indices)
            or any(len(set(indices[offset:offset + 4])) != 1
                   for offset in range(0, 16, 4))
            or len({indices[offset] for offset in range(0, 16, 4)}) != 4
            or tuple(indices) != episode_plan(bank, seed)[ordinal:ordinal + 16]):
        raise ValueError("Only the frozen matched four-day block plan may train")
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
                arm_started = time.perf_counter()
                arm = arms[name]
                buffer, rows = collect_days(arm["model"], bank, schema, indices,
                                            seed=seed, ordinal=ordinal, arm=name,
                                            should_stop=should_stop)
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
                                "compute_seconds": time.perf_counter() - arm_started}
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
    if (not training or not validation or set(arms) != set(NAMES)
            or any(day.split != DatasetSplit.TRAIN for day in training)
            or any(day.split != DatasetSplit.VALIDATION for day in validation)
            or len({day.instance_id for day in (*training, *validation)}) !=
               len(training) + len(validation)):
        raise ValueError("Only disjoint TRAIN and validation endpoints may be evaluated")
    models = {"initial": parent, **{name: arms[name]["model"] for name in NAMES}}
    endpoints = {name: {"train": evaluate_unguarded(model, training, schema, should_stop),
                        "validation": evaluate_unguarded(model, validation, schema, should_stop)}
                 for name, model in models.items()}
    return {"initial": endpoints.pop("initial"), "arms": endpoints}
