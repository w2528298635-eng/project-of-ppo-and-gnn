from dataclasses import replace
from types import SimpleNamespace

import pytest

from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.synthetic.budget import RunBudget
from vehicle_task_rl.synthetic.day_capacity import calibrate_fleets, select_fleet_sequence


def fleet_day(n, index):
    fleet = tuple(Vehicle(f'v{i:02d}', '叉车', 1, 'p') for i in range(32))
    tasks = tuple(Task(f't{i:02d}', str(i), 'transport', '叉车', 1, 0, 0, 0, 0, 75, 0, 75) for i in range(n))
    return DailyInstance(f'pilot-{index}', DatasetSplit.TRAIN, fleet, tasks,
                         ((0.,) * n,) * 32, ((0.,) * n,) * n, 1.)


@pytest.mark.parametrize('passing, expected', [(18, 20), (17, 24)])
def test_eighteen_of_twenty_selects_smallest_fleet(tmp_path, passing, expected):
    pilots = tuple(fleet_day(60 if i < passing else 65, i) for i in range(20))
    settings = SimpleNamespace(task_counts=(60,), fleet_sizes=(16, 20, 24), ect_limit_min=540)
    budget = RunBudget(tmp_path / 'budget.json', 1800)
    budget.begin_session()
    try:
        result = calibrate_fleets({60: pilots}, pilots[0].vehicles, settings, budget)
    finally:
        budget.close_session()
    assert len(result[60]) == expected
    assert len({v.vehicle_id for v in result[60]}) == expected
    # Inputs retained across fleet candidates: no service/routing changes.
    assert all(t.processing_min == 150 for p in pilots for t in p.tasks)
    assert select_fleet_sequence(pilots, pilots[0].vehicles) == select_fleet_sequence(pilots, pilots[0].vehicles)


def test_compatibility_before_global_capacity_and_expired_budget(tmp_path):
    day = fleet_day(60, 0)
    changed = replace(day, tasks=(replace(day.tasks[0], minimum_tonnage=2),) + day.tasks[1:])
    with pytest.raises(ValueError, match='compatible'):
        select_fleet_sequence((changed,), day.vehicles)
    settings = SimpleNamespace(task_counts=(60,), fleet_sizes=(16, 20), ect_limit_min=540)
    budget = RunBudget(tmp_path / 'expired.json', 1800)
    budget.state['elapsed_seconds'] = 1800
    with pytest.raises(TimeoutError, match='budget'):
        calibrate_fleets({60: (day,) * 20}, day.vehicles, settings, budget)


def test_higher_spec_coverage_takes_priority(day_trap_instance):
    order = select_fleet_sequence((day_trap_instance,), day_trap_instance.vehicles)
    assert order[0].tonnage == 2
    assert len(order) == 2
