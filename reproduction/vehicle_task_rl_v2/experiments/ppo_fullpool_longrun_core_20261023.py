"""Deterministic full-TRAIN PPO schedule and no-TEST model selection."""

import copy
import math

import numpy as np
import torch

from experiments.ppo_multistate_credit_signal_20261023 import _original
from experiments.ppo_paired_advantage_run_20261013 import evaluate_unguarded
from experiments.ppo_progress_kernel_20261009 import ProgressPPO
from vehicle_task_rl.algorithms.ppo import RolloutBuffer
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.graph.state_graph import build_state_graph_template


SEED = 24102301
UPDATES = 100
EPISODES_PER_UPDATE = 16
CHECKPOINT_UPDATES = (0, 20, 40, 60, 80, 100)


def schedule(seed: int) -> tuple[int, ...]:
    """Five complete seeded permutations plus one hundred sixth-permutation days."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Nonnegative integer training seed required")
    rng = np.random.default_rng(seed)
    permutations = [rng.permutation(300) for _ in range(6)]
    result = tuple(int(value) for value in np.concatenate(
        (*permutations[:5], permutations[5][:100])))
    if len(result) != UPDATES * EPISODES_PER_UPDATE:
        raise ValueError("Full-pool training schedule length differs")
    return result


def collect_complete(model, days, schema, indices, *, seed: int, ordinal: int,
                     should_stop=lambda: False) -> tuple[RolloutBuffer, list[dict]]:
    """Sample only original complete TRAIN days; never construct alternatives."""
    if (type(seed) is not int or seed < 0 or type(ordinal) is not int or ordinal < 0
            or not days or not indices or any(day.split != DatasetSplit.TRAIN for day in days)
            or any(type(index) is not int or not 0 <= index < len(days) for index in indices)):
        raise ValueError("Complete TRAIN-only on-policy request required")
    buffer, rows = RolloutBuffer(), []
    previous_mode = model.training
    model.eval()
    try:
        for offset, index in enumerate(indices):
            if should_stop():
                raise TimeoutError("Before complete TRAIN trajectory")
            day = days[index]
            original, _ = _original(
                model, day, schema, build_state_graph_template(day, schema),
                seed=seed + 100000 + ordinal + offset, buffer=buffer,
                should_stop=should_stop)
            if (len(original["actions"]) != day.n_tasks
                    or original["makespan"] > 720 + 1e-8
                    or original["filtered_candidates"] != 0
                    or not original["complete"]):
                raise ValueError("Incomplete or guarded original TRAIN day")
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


def make_ppo(parent, schema, should_stop=lambda: False) -> dict:
    """Fresh BC4-weight-start actor/critic and original-hyperparameter optimizer."""
    model = copy.deepcopy(parent)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
        parameter.grad = None
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
    trainer = ProgressPPO(
        model, optimizer, schema, order_mode="progress_balanced", top_k=5,
        clip_ratio=.2, entropy_coefficient=.01, value_coefficient=.5,
        max_grad_norm=.5, epochs=4, minibatch_size=32,
        action_time_features=True, target_kl=.02,
        full_buffer_diagnostics=True, should_stop=should_stop)
    return {"model": model, "optimizer": optimizer, "ppo": trainer}


def evaluate(model, days, schema, should_stop=lambda: False) -> dict:
    if not days or any(day.split == DatasetSplit.TEST for day in days):
        raise ValueError("Only TRAIN/VAL pure-greedy endpoints allowed")
    return evaluate_unguarded(model, days, schema, should_stop)


def choose_checkpoint(rows: list[dict]) -> int:
    if (not rows or len({row.get("update") for row in rows}) != len(rows)
            or any(type(row.get("update")) is not int
                   or row["update"] not in CHECKPOINT_UPDATES
                   or type(row.get("selection_tardiness")) not in (int, float)
                   or not math.isfinite(row["selection_tardiness"])
                   or row["selection_tardiness"] < 0 for row in rows)):
        raise ValueError("Unique finite frozen selection checkpoints required")
    return min(rows, key=lambda row: (row["selection_tardiness"], row["update"]))["update"]


def screen(selected: dict, baseline: dict) -> dict:
    """Gate a selected PPO model against BC4 without inspecting TEST."""
    keys = {"train30": 30, "selection15": 15,
            "gate30": 30, "validation45": 45}
    if (set(selected) != set(keys) | {"update"} or set(baseline) != set(keys)
            or type(selected["update"]) is not int
            or selected["update"] not in CHECKPOINT_UPDATES):
        raise ValueError("Frozen TRAIN/VAL screen fields required; TEST forbidden")
    for name, length in keys.items():
        for row in (selected[name], baseline[name]):
            if (type(row) not in (tuple, list) or len(row) != length
                    or any(type(value) not in (int, float)
                           or not math.isfinite(value) or value < 0 for value in row)):
                raise ValueError("Finite complete screen days required")
    gain = {name: sum(baseline[name]) - sum(selected[name]) for name in keys}
    gate_base = sum(baseline["gate30"])
    per_day_gate = [before - after for before, after in
                    zip(baseline["gate30"], selected["gate30"])]
    gain_without_best = gain["gate30"] - max(per_day_gate)
    passed = (selected["update"] > 0 and gain["train30"] > 1e-8
              and gate_base > 0 and gain["gate30"] >= .02 * gate_base
              and gain["validation45"] > 1e-8
              and gain_without_best > 1e-8)
    return {"passed": bool(passed), "gain_minutes": gain,
            "gate_gain_percent": 100 * gain["gate30"] / gate_base if gate_base else 0.,
            "gate_gain_excluding_best_day_minutes": gain_without_best,
            "selected_update": selected["update"],
            "single_seed_only": True, "test_evaluation": False}
