from __future__ import annotations

from tests.instances.test_due_dates import make_instance
from vehicle_task_rl.instances.sampling import sample_training_instance
from vehicle_task_rl.training.trainer import (
    choose_curriculum_instance,
    fixed_training_subinstances,
)


def test_sampling_is_deterministic_unique_and_recomputes_reference() -> None:
    source = make_instance(100)
    first = sample_training_instance(source, 20, seed=9)
    second = sample_training_instance(source, 20, seed=9)
    assert first == second
    assert first.n_tasks == 20
    assert len({task.task_id for task in first.tasks}) == 20
    assert first.h_ref > 0
    assert all(task.due_min > 0 for task in first.tasks)


def test_sampling_different_seed_changes_selection() -> None:
    source = make_instance(100)
    one = sample_training_instance(source, 20, seed=1)
    two = sample_training_instance(source, 20, seed=2)
    assert [task.task_id for task in one.tasks] != [task.task_id for task in two.tasks]


def test_training_monitor_subinstance_is_fixed_outside_rollout_seed() -> None:
    source = make_instance(100)
    first = fixed_training_subinstances([source], 20)
    second = fixed_training_subinstances([source], 20)
    assert first == second


def test_numeric_curriculum_size_never_uses_too_small_source() -> None:
    import random

    small = make_instance(20)
    large = make_instance(100)
    selected = choose_curriculum_instance(random.Random(3), [small, large], 50, 7)
    assert selected.n_tasks == 50
