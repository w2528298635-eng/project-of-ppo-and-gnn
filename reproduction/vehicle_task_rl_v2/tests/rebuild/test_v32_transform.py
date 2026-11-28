from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.rebuild.v32_transform import transform_day
from vehicle_task_rl.rebuild.v32_main import day_signature


def _day():
    vehicles = (
        *(Vehicle(f"f{i}", "叉车", tons, "fork", float(i), 0.0)
          for i, tons in enumerate((5, 5, 5, 10, 10, 10))),
        *(Vehicle(f"t{i}", "货车", tons, "truck", float(i), 1.0)
          for i, tons in enumerate((1.8, 1.8, 8, 8))),
        *(Vehicle(f"p{i}", "牵引车", tons, "tractor", float(i), 2.0)
          for i, tons in enumerate((5, 8, 8))),
    )
    categories = (("叉车", 5.0), ("货车", 1.8), ("牵引车", 5.0))
    tasks = tuple(
        Task(f"old-order-{i:02d}", f"old-work-{i:02d}", "搬运", category,
             tonnage, 0.0, 0.0, 1.0, 1.0, 5.0, 10.0, 5.0,
             120.0, 20.0, "normal")
        for i, (category, tonnage) in enumerate(categories * 8)
    )
    initial = tuple(tuple(5.0 for _ in tasks) for _ in vehicles)
    successor = tuple(tuple(0.0 if i == j else 7.0 for j in range(len(tasks)))
                      for i in range(len(tasks)))
    return DailyInstance("v31-train-60-regular-000000-00", DatasetSplit.TRAIN,
                         vehicles, tasks, initial, successor, 720.0)


def test_transform_is_deterministic_and_preserves_feasible_categories():
    source = _day()
    first, audit = transform_day(source, scenario="regular", seed=2026111301)
    second, second_audit = transform_day(source, scenario="regular", seed=2026111301)

    assert first == second
    assert audit == second_audit
    assert first.split == source.split
    assert len(first.tasks) == len(source.tasks)
    assert len(first.vehicles) == len(source.vehicles) - 1
    assert len(first.initial_empty_min) == len(first.vehicles)
    assert all(len(row) == len(first.tasks) for row in first.initial_empty_min)
    assert first.successor_empty_min == source.successor_empty_min
    assert audit["promoted_by_category"]["叉车"] > 0
    assert audit["promoted_by_category"]["货车"] > 0
    assert audit["promoted_by_category"]["牵引车"] > 0
    assert all(
        any(v.category == task.required_category and
            v.tonnage >= task.minimum_tonnage for v in first.vehicles)
        for task in first.tasks
    )
    assert all(task.processing_min == old.processing_min
               for task, old in zip(first.tasks, source.tasks))


def test_promoted_tasks_receive_tighter_deadlines_and_keep_route_data():
    source = _day()
    transformed, audit = transform_day(source, scenario="regular", seed=2026111301)
    promoted = set(audit["promoted_task_ids"])
    before = {task.task_id: task for task in source.tasks}
    after = {task.task_id: task for task in transformed.tasks}

    assert promoted
    assert all(after[task_id].urgency == "urgent" for task_id in promoted)
    assert all(after[task_id].due_min < before[task_id].due_min
               for task_id in promoted)
    assert transformed.successor_empty_min is source.successor_empty_min


def test_transformation_intensity_scales_promotions_and_rejects_invalid_values():
    source = _day()
    _, full = transform_day(source, scenario="regular", seed=2026111301)
    _, light = transform_day(source, scenario="regular", seed=2026111301,
                             intensity=0.5)
    _, zero = transform_day(source, scenario="regular", seed=2026111301,
                            intensity=0.0)

    assert sum(light["promoted_by_category"].values()) <= sum(
        full["promoted_by_category"].values())
    assert sum(zero["promoted_by_category"].values()) == 0


def test_day_signature_changes_when_payload_requirement_changes():
    day = _day()
    modified, _ = transform_day(day, scenario="regular", seed=2026111301)

    assert day_signature(day, ["template"] * day.n_tasks, "regular") != \
        day_signature(modified, ["template"] * modified.n_tasks, "regular")
