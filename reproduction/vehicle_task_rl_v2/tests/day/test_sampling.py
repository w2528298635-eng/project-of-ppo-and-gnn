from collections import Counter, defaultdict

import numpy as np

from vehicle_task_rl.domain import Vehicle
from vehicle_task_rl.synthetic.day_sampling import make_base_day, sample_orders
from vehicle_task_rl.synthetic.generation import handling_minutes
from .test_split import balanced_library
from .pipeline_fixture import tiny_settings


def test_repeatable_correlated_sampling():
    pool = balanced_library()
    weights = {'叉车': .58, '货车': .25, '牵引车': .17}
    result = sample_orders(pool, weights, 60, 20261005)
    assert result == sample_orders(pool, weights, 60, 20261005)
    assert len(result.templates) == len(result.batch_ids) == 60
    actual = Counter(t.required_category for t in result.templates)
    assert max(abs(actual[c] - 60 * weights[c]) for c in weights) <= 1
    batches = defaultdict(list)
    for t, batch in zip(result.templates, result.batch_ids):
        assert t in pool
        if batch is not None:
            batches[batch].append(t)
    assert batches
    for tasks in batches.values():
        assert 3 <= len(tasks) <= 6
        assert len({(t.business_subtype, t.destination_id, t.required_category) for t in tasks}) == 1


def test_base_day_preserves_joint_fields_and_stage_rng(tmp_path):
    settings = tiny_settings(tmp_path)
    sample = sample_orders(balanced_library(), {'叉车': .5, '货车': .25, '牵引车': .25}, 60, 10)
    fleet = tuple(Vehicle(c, c, 10, 'p', 121., 31.) for c in ('叉车', '货车', '牵引车'))

    class Table:
        def time(self, a, b):
            return 3. if a != b else 0.

    day = make_base_day(sample, fleet, Table(), settings, instance_id='fixture', split='train')
    assert day.h_ref == 1
    assert day.vehicles == fleet
    assert day == make_base_day(sample, fleet, Table(), settings, instance_id='fixture', split='train')
    for task, t in zip(day.tasks, sample.templates):
        assert (task.required_category, task.minimum_tonnage, task.origin_lon, task.destination_lon) == (
            t.required_category, t.minimum_tonnage, t.origin_lon, t.destination_lon)
        lo, hi = settings.handling_ranges[t.required_category]
        assert lo <= task.load_min <= hi and lo <= task.unload_min <= hi
        assert (task.load_min, task.unload_min) == handling_minutes(
            settings.seed, 'fixture', task.task_id, t.required_category, settings.handling_ranges)
    assert any(t.load_min != t.unload_min for t in day.tasks)
    assert np.asarray(day.initial_empty_min).shape == (3, 60)
