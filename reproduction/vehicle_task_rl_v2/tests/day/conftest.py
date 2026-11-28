from pathlib import Path

import pytest

from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle


PROJECT = Path(__file__).resolve().parents[2]


@pytest.fixture
def day_trap_instance():
    vehicles = (Vehicle('v0-small', '叉车', 1, 'p'), Vehicle('v1-large', '叉车', 2, 'p'))
    tasks = tuple(Task(str(i), str(i), 'transport', '叉车', ton, 0, 0, 0, 0,
                       duration / 2, 0, duration / 2, due)
                  for i, (ton, duration, due) in enumerate(((1, 250, 300), (2, 500, 500))))
    return DailyInstance('trap', DatasetSplit.TRAIN, vehicles, tasks,
                         ((0., 0.), (0., 0.)), ((0., 0.), (0., 0.)), 500.)
