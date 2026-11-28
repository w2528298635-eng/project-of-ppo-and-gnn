"""Conditional short PPO A/B with four-alternative first actor credit."""

import numpy as np

from experiments import ppo_first_multi_alt_signal_20261017 as signal
from vehicle_task_rl.algorithms.ppo import RolloutBuffer


RUN = signal.RUN
NAMES = ("control", "treatment")


def collect_days(model, bank, schema, indices=None, *, seed, ordinal, arm,
                 should_stop=lambda: False):
    if (arm not in NAMES or not bank or type(seed) is not int
            or type(ordinal) is not int):
        raise ValueError("Fixed on-policy collection identity required")
    if indices is None:
        indices = tuple(range(len(bank)))
    if (not indices or any(type(index) is not int or not 0 <= index < len(bank)
                           for index in indices)):
        raise ValueError("Complete TRAIN indices required")
    buffer, rows = RolloutBuffer(), []
    for offset, index in enumerate(indices):
        if should_stop():
            raise TimeoutError("Before complete TRAIN trajectory")
        day = bank[index]
        row = signal.multi_alt_rollout(
            model, day, schema, seed=seed + 100000 + ordinal + offset,
            buffer=buffer, should_stop=should_stop)
        rows.append({**row, "total_tardiness": row["original_tardiness"],
                     "makespan": row["original_makespan"],
                     "actions": row["original_actions"]})
    if (len(buffer) != sum(bank[index].n_tasks for index in indices)
            or sum(entry.done for entry in buffer.entries) != len(indices)):
        raise ValueError("Incomplete original on-policy paths")
    buffer.finish(1., 1.)
    if arm == "treatment":
        position = 0
        for index, row in zip(indices, rows):
            buffer.advantages[position] = row["raw_advantage"]
            position += bank[index].n_tasks
    if not np.isfinite(buffer.advantages).all() or not np.isfinite(buffer.returns).all():
        raise FloatingPointError("Nonfinite PPO buffer")
    return buffer, rows
