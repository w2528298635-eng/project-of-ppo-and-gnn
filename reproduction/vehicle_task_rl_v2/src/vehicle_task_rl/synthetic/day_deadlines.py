"""Uniform daily due slots, correlated blocks, and physical lower-bound matching."""
from collections import defaultdict
from dataclasses import dataclass, replace
import math

from vehicle_task_rl.baselines import ect_reference
from vehicle_task_rl.domain import DailyInstance
from .day_sampling import SampledOrders
from .generation import rng_for


@dataclass(frozen=True)
class DeadlineAssignment:
    instance: DailyInstance
    slot_bins: tuple[int, ...]
    correlated_batch_ids: tuple[str | None, ...]
    fallback_reasons: tuple[str, ...]


def assign_day_deadlines(instance: DailyInstance, sampled: SampledOrders, *, seed: int,
                         start_min: int = 60, end_min: int = 720,
                         bin_count: int = 12) -> DeadlineAssignment:
    n = instance.n_tasks
    if n != len(sampled.templates) or n != len(sampled.batch_ids) or n == 0:
        raise ValueError('order alignment mismatch')
    if (start_min, end_min, bin_count) != (60, 720, 12):
        raise ValueError('unapproved due-slot contract')
    r = rng_for(seed, instance.instance_id, 'day_due_slots')
    counts = [n // bin_count] * bin_count
    extras = list(range(bin_count))
    r.shuffle(extras)
    for b in extras[:n % bin_count]:
        counts[b] += 1
    slots = []
    for b, count in enumerate(counts):
        left, right = start_min + b * 55, start_min + (b + 1) * 55
        ticks = list(range(left, right + (1 if b == bin_count - 1 else 0), 5))
        slots.extend((r.choice(ticks), b) for _ in range(count))
    slots.sort()
    earliest = []
    for j, task in enumerate(instance.tasks):
        compatible = [v for v, vehicle in enumerate(instance.vehicles)
                      if vehicle.category == task.required_category and vehicle.tonnage >= task.minimum_tonnage]
        if not compatible:
            raise ValueError('due matching has no compatible vehicle')
        e = min(instance.initial_empty_min[v][j] for v in compatible) + task.processing_min
        if not math.isfinite(e) or e < 0:
            raise ValueError('due matching lower bound must be finite nonnegative')
        earliest.append(e)
    tie_order = list(range(n))
    r.shuffle(tie_order)
    priorities = {j: i for i, j in enumerate(tie_order)}

    def match(jobs, indices):
        available = sorted(indices, key=lambda i: (slots[i], i))
        result = {}
        for j in sorted(jobs, key=lambda j: (-earliest[j], priorities[j])):
            index = next((i for i in available if slots[i][0] >= earliest[j]), None)
            if index is None:
                return None
            result[j] = index
            available.remove(index)
        return result

    if match(range(n), range(n)) is None:
        raise ValueError('no complete physical due-slot matching')
    batches = defaultdict(list)
    for j, batch in enumerate(sampled.batch_ids):
        if batch is not None:
            batches[batch].append(j)
    order = sorted(batches)
    r.shuffle(order)
    remaining_jobs, remaining_slots = set(range(n)), set(range(n))
    assigned, correlated, fallback = {}, [None] * n, []
    for batch in order:
        jobs = batches[batch]
        if not 3 <= len(jobs) <= 6:
            fallback.append(f'{batch}:invalid_batch_size')
            continue
        available = sorted(remaining_slots)
        blocks = [available[i:i + len(jobs)] for i in range(len(available) - len(jobs) + 1)
                  if slots[available[i + len(jobs) - 1]][1] - slots[available[i]][1] <= 1]
        r.shuffle(blocks)
        accepted = False
        for block in blocks:
            allocation = match(jobs, block)
            if allocation is None or match(remaining_jobs - set(jobs), remaining_slots - set(block)) is None:
                continue
            assigned.update(allocation)
            remaining_jobs.difference_update(jobs)
            remaining_slots.difference_update(block)
            for j in jobs:
                correlated[j] = batch
            accepted = True
            break
        if not accepted:
            fallback.append(f'{batch}:no_safe_adjacent_slot_block')
    final = match(remaining_jobs, remaining_slots)
    if final is None:
        raise RuntimeError('residual due matching invariant broken')
    assigned.update(final)
    tasks = tuple(replace(t, due_min=slots[assigned[j]][0], earliest_completion_min=earliest[j])
                  for j, t in enumerate(instance.tasks))
    updated = replace(instance, tasks=tasks, h_ref=max(1., ect_reference(instance).makespan))
    return DeadlineAssignment(updated, tuple(slots[assigned[j]][1] for j in range(n)),
                              tuple(correlated), tuple(fallback))
