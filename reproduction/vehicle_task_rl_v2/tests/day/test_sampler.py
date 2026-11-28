from collections import Counter
from dataclasses import replace

import pytest

from tests.env.test_scheduling import make_instance
from vehicle_task_rl.training.day_sampler import ScaleDaySampler


def days():
    base = make_instance()
    return [replace(base, instance_id=f'{n}-{i}', tasks=base.tasks[:n])
            for n, count in ((1, 3), (2, 2)) for i in range(count)]


def test_scale_sampler_balances_and_restores():
    instances = days()
    sampler = ScaleDaySampler(instances, 31)
    first = [sampler.next_index() for _ in range(10)]
    scales = Counter(instances[i].n_tasks for i in first)
    assert max(scales.values()) - min(scales.values()) <= 1
    assert len(set(i for i in first[:6] if instances[i].n_tasks == 1)) == 3
    assert len(set(i for i in first[:4] if instances[i].n_tasks == 2)) == 2
    saved = sampler.state_dict()
    remaining = [sampler.next_index() for _ in range(20)]
    resumed = ScaleDaySampler(instances, 999, saved)
    assert [resumed.next_index() for _ in range(20)] == remaining


def test_scale_sampler_rejects_changed_or_duplicate_pool():
    instances = days()
    state = ScaleDaySampler(instances, 1).state_dict()
    with pytest.raises(ValueError):
        ScaleDaySampler(instances[:-1], 1, state)
    with pytest.raises(ValueError):
        ScaleDaySampler([instances[0], instances[0]], 1)
