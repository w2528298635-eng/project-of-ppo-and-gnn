from __future__ import annotations

from dataclasses import replace

from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.instances.due_dates import generate_due_dates


def make_instance(count: int = 100) -> DailyInstance:
    vehicles = (Vehicle("V1", "叉车", 5.0, "A"), Vehicle("V2", "叉车", 5.0, "B"))
    tasks = tuple(
        Task(
            task_id=f"T{i:03d}",
            work_order_id=f"W{i:03d}",
            task_type="厂内闪送",
            required_category="叉车",
            minimum_tonnage=3.0,
            origin_lon=121.0,
            origin_lat=31.0,
            destination_lon=121.1,
            destination_lat=31.1,
            load_min=5,
            loaded_travel_min=20,
            unload_min=5,
        )
        for i in range(count)
    )
    initial = tuple(tuple(10.0 for _ in tasks) for _ in vehicles)
    successor = tuple(tuple(5.0 for _ in tasks) for _ in tasks)
    return DailyInstance("day", DatasetSplit.TRAIN, vehicles, tasks, initial, successor, 1800.0)


def test_due_dates_are_reproducible_rounded_and_not_optimistically_impossible() -> None:
    first = generate_due_dates(make_instance(), seed=7)
    second = generate_due_dates(make_instance(), seed=7)

    assert first == second
    assert all(task.due_min >= task.earliest_completion_min for task in first.tasks)
    assert all(task.due_min % 5 == 0 for task in first.tasks)


def test_due_date_urgency_counts_are_exact_for_balanced_fixture() -> None:
    generated = generate_due_dates(make_instance(), seed=17)
    counts = {
        label: sum(task.urgency == label for task in generated.tasks)
        for label in ("urgent", "normal", "relaxed")
    }
    assert counts == {"urgent": 20, "normal": 60, "relaxed": 20}


def test_due_dates_change_with_seed() -> None:
    one = generate_due_dates(make_instance(20), seed=1)
    two = generate_due_dates(make_instance(20), seed=2)
    assert [task.due_min for task in one.tasks] != [task.due_min for task in two.tasks]
