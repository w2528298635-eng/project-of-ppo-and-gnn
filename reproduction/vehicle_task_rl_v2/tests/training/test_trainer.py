from __future__ import annotations

import json
import pickle
from dataclasses import replace

from tests.env.test_scheduling import make_instance
from vehicle_task_rl.training.trainer import Trainer, load_all_instances


def test_load_all_instances_ignores_legacy_split_labels(tmp_path) -> None:
    expected_ids = []
    for split, suffix in (("train", "a"), ("validation", "b"), ("test", "c")):
        directory = tmp_path / "instances" / split
        directory.mkdir(parents=True)
        instance = replace(make_instance(), instance_id=f"day-{suffix}")
        with (directory / f"{suffix}.pkl").open("wb") as stream:
            pickle.dump(instance, stream)
        expected_ids.append(instance.instance_id)

    loaded = load_all_instances(tmp_path)

    assert [instance.instance_id for instance in loaded] == expected_ids


def test_resume_reconstructs_stage_local_no_improvement_count(tmp_path) -> None:
    trainer = Trainer.__new__(Trainer)
    trainer.best_score = 10.0
    trainer.metrics_path = tmp_path / "metrics.jsonl"
    records = [
        {"stage": "old", "training_total_tardiness": 20.0},
        {"stage": "stable50", "training_total_tardiness": 9.0},
        {"stage": "stable50", "training_total_tardiness": 12.0},
        {"stage": "stable50", "training_total_tardiness": 15.0},
    ]
    trainer.metrics_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    assert trainer._recover_no_improvement("stable50") == 2
