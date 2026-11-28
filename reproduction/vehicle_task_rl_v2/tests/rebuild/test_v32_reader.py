import json
import pickle
from dataclasses import replace

import pytest

from tests.rebuild.test_v32_transform import _day
from vehicle_task_rl.rebuild.legacy_audit import file_sha256
from vehicle_task_rl.rebuild.v32_main import VERSION, day_signature
from vehicle_task_rl.rebuild.v32_reader import load_v32_cohort


def _sealed_train_tree(tmp_path):
    target = tmp_path / "data" / "synthetic" / "day_v32"
    instance_id = "v32-train-60-regular-000000-00"
    day = replace(_day(), instance_id=instance_id)
    template_ids = [f"template-{i}" for i in range(day.n_tasks)]
    signature = day_signature(day, template_ids, "regular")
    metadata = {"trace": {"template_ids": template_ids},
                "signature_sha256": signature}
    instance_rel = f"instances/train/{instance_id}.pkl"
    metadata_rel = f"metadata/train/{instance_id}.json"
    instance_path, metadata_path = target / instance_rel, target / metadata_rel
    instance_path.parent.mkdir(parents=True)
    metadata_path.parent.mkdir(parents=True)
    instance_path.write_bytes(pickle.dumps(day, protocol=5))
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    normalization_path = target / "normalization.json"
    normalization_path.write_text("{}", encoding="utf-8")
    files = {
        f"data/synthetic/day_v32/{instance_rel}": file_sha256(instance_path),
        f"data/synthetic/day_v32/{metadata_rel}": file_sha256(metadata_path),
    }
    manifest = {
        "complete": True,
        "version": VERSION,
        "test_contents_read": False,
        "counts": {"train": 1},
        "normalization_sha256": file_sha256(normalization_path),
        "files": files,
        "records": [{"cohort": "train", "instance_id": instance_id,
                     "instance_path": instance_rel,
                     "metadata_path": metadata_rel,
                     "scenario": "regular",
                     "signature_sha256": signature}],
    }
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return target, day


def test_reader_resolves_manifest_project_relative_paths(tmp_path):
    target, expected = _sealed_train_tree(tmp_path)

    assert load_v32_cohort(target, "train") == [expected]


def test_reader_blocks_test_before_accessing_dataset(tmp_path):
    with pytest.raises(PermissionError, match="TEST"):
        load_v32_cohort(tmp_path / "does-not-exist", "test")
