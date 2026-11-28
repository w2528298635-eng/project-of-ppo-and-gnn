from __future__ import annotations

from tests.env.test_scheduling import make_instance
from vehicle_task_rl.baselines import ect_reference


def test_ect_completes_every_task_once_and_is_deterministic() -> None:
    instance = make_instance()
    first = ect_reference(instance)
    second = ect_reference(instance)
    assert first == second
    assert len(first.assignments) == instance.n_tasks
    assert {task for _, task in first.assignments} == set(range(instance.n_tasks))
    assert first.makespan == max(first.completion_min)
