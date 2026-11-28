"""Stage C may read sealed TRAIN without weakening the blind TEST gate."""

import json

import pytest

from tests.rebuild.test_v31_main import fixture_tree
from vehicle_task_rl.rebuild.legacy_audit import file_sha256
from vehicle_task_rl.rebuild.v31_main import seal_main


def prepared(tmp_path):
    old, new, formal, source_hashes = fixture_tree(tmp_path)
    identity = "v3-v31-test-2-regular-000000-00"
    test_dir = new / "instances" / "test"
    metadata_dir = new / "metadata" / "test"
    test_dir.mkdir(parents=True)
    metadata_dir.mkdir(parents=True)
    (test_dir / f"{identity}.pkl").write_bytes(b"blind TEST bytes")
    (metadata_dir / f"{identity}.json").write_text("blind TEST metadata")
    seal_main(old, new, formal, source_hashes=source_hashes)
    receipt_path = tmp_path / "diagnostics" / "ppo_rebuild_20261108" / "v31_manifest_receipt.json"
    receipt_path.write_text(json.dumps({
        "complete": True, "manifest_sha256": file_sha256(new / "manifest.json"),
        "normalization_sha256": file_sha256(new / "normalization.json")}),
        encoding="utf-8")
    budget_path = tmp_path / "diagnostics" / "ppo_rebuild_20261108" / "budget.json"
    budget = json.loads(budget_path.read_text())
    budget["stage"] = "C"
    budget["status"] = "stage_c_active"
    budget["sessions"][-1]["end_utc_epoch"] = 120
    budget["sessions"][-1]["elapsed_seconds"] = 100
    budget["sessions"].append({"stage": "C", "start_utc_epoch": 130,
                               "end_utc_epoch": None})
    budget_path.write_text(json.dumps(budget), encoding="utf-8")
    return new, budget_path, budget


def test_historical_b3_complete_allows_c_train_but_not_test(tmp_path):
    from vehicle_task_rl.rebuild.v31_reader import load_v31_cohort

    new, budget_path, budget = prepared(tmp_path)
    assert len(load_v31_cohort(new, "train")) == 1
    with pytest.raises(PermissionError, match="TEST"):
        load_v31_cohort(new, "test")
    with pytest.raises(PermissionError, match="TEST"):
        load_v31_cohort(new, "test", allow_test=True)
    budget["sessions"][1]["end_utc_epoch"] = None
    budget_path.write_text(json.dumps(budget), encoding="utf-8")
    with pytest.raises(ValueError, match="B3"):
        load_v31_cohort(new, "train")


def test_reader_refuses_changed_sealer_identity(tmp_path):
    from vehicle_task_rl.rebuild.v31_reader import load_v31_cohort

    new, _, _ = prepared(tmp_path)
    manifest_path = new / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["sealer_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="sealer|identity"):
        load_v31_cohort(new, "train")
