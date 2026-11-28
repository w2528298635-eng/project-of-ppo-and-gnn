from collections import Counter, defaultdict
from dataclasses import replace

import pytest

from vehicle_task_rl.synthetic.day_deadlines import assign_day_deadlines
from vehicle_task_rl.synthetic.day_sampling import SampledOrders
from .test_capacity import fleet_day
from .test_split import template


@pytest.mark.parametrize('n', [60, 80, 100])
def test_uniform_slots_do_not_create_individual_impossibility(n):
    raw = fleet_day(n, 1)
    raw = replace(raw, tasks=tuple(replace(t, load_min=10, unload_min=10) for t in raw.tasks))
    batches = tuple(f'b-{i // 5}' if i < n // 2 else None for i in range(n))
    sample = SampledOrders(tuple(template(i) for i in range(n)), batches)
    result = assign_day_deadlines(raw, sample, seed=20261005)
    bins = Counter(result.slot_bins)
    assert len(bins) == 12 and max(bins.values()) - min(bins.values()) <= 1
    assert all(60 <= t.due_min <= 720 and t.due_min % 5 == 0 for t in result.instance.tasks)
    assert all(t.earliest_completion_min == 20 and t.due_min >= 20 for t in result.instance.tasks)
    assert result == assign_day_deadlines(raw, sample, seed=20261005)
    by_batch = defaultdict(list)
    for batch, bin_index in zip(result.correlated_batch_ids, result.slot_bins):
        if batch is not None:
            by_batch[batch].append(bin_index)
    assert by_batch
    assert all(max(values) - min(values) <= 1 for values in by_batch.values())
    assert [t.processing_min for t in result.instance.tasks] == [20] * n
    assert result.instance.initial_empty_min == raw.initial_empty_min


def test_failed_batch_preserves_residual_matching():
    raw = fleet_day(12, 1)
    raw = replace(raw, tasks=tuple(replace(t, load_min=10, unload_min=10) for t in raw.tasks))
    sample = SampledOrders(tuple(template(i) for i in range(12)), ('too-wide',) * 4 + (None,) * 8)
    result = assign_day_deadlines(raw, sample, seed=10)
    assert all(batch is None for batch in result.correlated_batch_ids)
    assert result.fallback_reasons == ('too-wide:no_safe_adjacent_slot_block',)
    assert Counter(result.slot_bins) == Counter(range(12))


def test_impossible_matching_does_not_move_slots(day_trap_instance):
    raw = replace(day_trap_instance, tasks=tuple(replace(t, load_min=721, unload_min=0) for t in day_trap_instance.tasks))
    sample = SampledOrders((template(0), template(1)), (None, None))
    with pytest.raises(ValueError, match='matching'):
        assign_day_deadlines(raw, sample, seed=1)
