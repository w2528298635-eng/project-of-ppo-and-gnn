"""V3.1 must seal non-TEST evidence while keeping its new TEST blind."""

from dataclasses import replace
import json
from pathlib import Path
import pickle

import pytest

from tests.rebuild.test_v3_pilot import fixture_protocol, fixture_source
from vehicle_task_rl.rebuild.legacy_audit import file_sha256
from vehicle_task_rl.rebuild.v3_formal import complete_day_signature, make_formal_day

def api():
    from vehicle_task_rl.rebuild import v31_main
    return v31_main


def mini_formal():
    return {"task_counts": [2], "scenarios": ["regular"],
            "cohorts": {name: {"count": 1} for name in
                        ("train", "development", "confirmation", "test")},
            "max_attempts_per_accepted_day": 3}


def fixture_tree(tmp_path):
    old = tmp_path / "data" / "synthetic" / "old"
    new = tmp_path / "data" / "synthetic" / "new"
    stage = tmp_path / "diagnostics" / "ppo_rebuild_20261108"
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    stage.mkdir(parents=True)
    (new / "test_generation.json").write_text(json.dumps({
        "seed": 2026111014, "count": 1,
        "identities": ["v3-v31-test-2-regular-000000-00"],
        "model_loaded_or_evaluated": False, "old_test_used": False}), encoding="utf-8")
    (old / "progress.json").write_text(json.dumps({
        "status": "failed_insufficient_accepted", "cohort": "ood",
        "scale": 80, "scenario": "high_load", "slot": 0,
        "accepted_count": 4, "attempt_count": 7}), encoding="utf-8")
    (stage / "budget.json").write_text(json.dumps({
        "stage": "B3", "status": "active",
        "sessions": [{"stage": "B2", "end_utc_epoch": 10},
                     {"stage": "B3", "start_utc_epoch": 20,
                      "end_utc_epoch": None, "elapsed_seconds": None}],
        "stage_limits_seconds": {"B3": 21600}}), encoding="utf-8")
    formal = mini_formal()
    formal_path = stage / "v3_formal_protocol.json"
    pilot_path = stage / "v3_pilot_protocol.json"
    attempts_path = stage / "v3_pilot_attempts.json"
    formal_path.write_text(json.dumps(formal), encoding="utf-8")
    pilot_path.write_text(json.dumps(fixture_protocol()), encoding="utf-8")
    attempts_path.write_text("{}", encoding="utf-8")
    source_hashes = {name: file_sha256(path) for name, path in {
        "formal": formal_path, "pilot": pilot_path,
        "pilot_attempts": attempts_path}.items()}
    for offset, cohort in enumerate(("train", "development", "confirmation")):
        day, trace, verdict = make_formal_day(
            fixture_source(), fixture_protocol(), cohort=cohort, scale=2,
            scenario="regular", slot=0, attempt=0)
        day = replace(day, tasks=tuple(replace(task, due_min=task.due_min + 5 * offset)
                                       for task in day.tasks))
        signature = complete_day_signature(day, trace)
        identity = day.instance_id
        instance_dir = old / "instances" / cohort
        metadata_dir = old / "metadata" / cohort
        instance_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)
        (instance_dir / f"{identity}.pkl").write_bytes(pickle.dumps(day, protocol=5))
        (metadata_dir / f"{identity}.json").write_text(json.dumps({
            "instance_id": identity, "cohort": cohort, "trace": trace,
            "signature_sha256": signature, "witness_rule": verdict["witness_rule"],
            "witness_action_pairs_sha256": verdict["witness_action_pairs_sha256"],
            "construction_witness_within_720": True,
            "formal_protocol_sha256": source_hashes["formal"],
            "reference_rule_metrics": verdict["baseline_metrics"]}), encoding="utf-8")
    return old, new, formal, source_hashes


def test_new_test_generation_uses_independent_versioned_identity_and_no_scores(tmp_path):
    output = tmp_path / "new"
    source = fixture_source()
    result = api().generate_new_test(source, fixture_protocol(), mini_formal(), output,
                                     seed=2026111014, budget_check=lambda: None)
    assert result["count"] == 1
    names = list((output / "instances" / "test").glob("*.pkl"))
    assert [p.stem for p in names] == ["v3-v31-test-2-regular-000000-00"]
    meta = json.loads((output / "metadata" / "test" / (names[0].stem + ".json")).read_text())
    assert meta["instance_id"] == names[0].stem
    assert "reference_rule_metrics" not in meta


def test_new_test_generation_does_not_hide_unexpected_source_error(tmp_path, monkeypatch):
    def corrupt_source(*args, **kwargs):
        raise ValueError("invalid source schema")

    monkeypatch.setattr(api(), "make_candidate", corrupt_source)
    with pytest.raises(ValueError, match="invalid source schema"):
        api().generate_new_test(fixture_source(), fixture_protocol(), mini_formal(),
                                tmp_path / "new", seed=2026111014,
                                budget_check=lambda: None)


def test_seal_main_rebuilds_train_only_normalization_and_never_reads_test(tmp_path):
    old, new, formal, source_hashes = fixture_tree(tmp_path)
    (new / "instances" / "test").mkdir(parents=True)
    (new / "metadata" / "test").mkdir(parents=True)
    identity = "v3-v31-test-2-regular-000000-00"
    (new / "instances" / "test" / f"{identity}.pkl").write_bytes(b"intentionally not a pickle")
    (new / "metadata" / "test" / f"{identity}.json").write_text("not json", encoding="utf-8")
    manifest = api().seal_main(old, new, formal, source_hashes=source_hashes)
    assert manifest["complete"] is True
    assert manifest["counts"] == {"train": 1, "development": 1,
                                  "confirmation": 1, "test": 1}
    assert manifest["test_contents_read"] is False
    assert manifest["sealer_sha256"] == file_sha256(Path(api().__file__))
    assert json.loads((new / "normalization.json").read_text())["fit_day_count"] == 1
    with pytest.raises(ValueError, match="stage|budget|terminal"):
        api().load_main_cohort(new, "train")
    budget_path = tmp_path / "diagnostics" / "ppo_rebuild_20261108" / "budget.json"
    budget = json.loads(budget_path.read_text())
    budget["status"] = "stage_b3_complete"
    budget["sessions"][-1]["end_utc_epoch"] = 120
    budget["sessions"][-1]["elapsed_seconds"] = 100
    budget_path.write_text(json.dumps(budget), encoding="utf-8")
    assert len(api().load_main_cohort(new, "train")) == 1
    with pytest.raises(PermissionError, match="TEST"):
        api().load_main_cohort(new, "test")


def test_seal_rejects_missing_or_extra_non_test_file(tmp_path):
    old, new, formal, source_hashes = fixture_tree(tmp_path)
    (old / "metadata" / "train" / "v3-train-2-regular-000000-00.json").unlink()
    with pytest.raises(ValueError, match="missing|mismatch"):
        api().seal_main(old, new, formal, source_hashes=source_hashes)
    assert not (new / "manifest.json").exists()


def test_seal_rejects_changed_formal_protocol(tmp_path):
    old, new, formal, source_hashes = fixture_tree(tmp_path)
    (tmp_path / "diagnostics" / "ppo_rebuild_20261108" /
     "v3_formal_protocol.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="protocol|hash"):
        api().seal_main(old, new, formal, source_hashes=source_hashes)
    assert not (new / "manifest.json").exists()


def test_seal_accepts_new_test_on_second_frozen_attempt(tmp_path):
    old, new, formal, source_hashes = fixture_tree(tmp_path)
    (new / "instances" / "test").mkdir(parents=True)
    (new / "metadata" / "test").mkdir(parents=True)
    identity = "v3-v31-test-2-regular-000000-01"
    (new / "instances" / "test" / f"{identity}.pkl").write_bytes(b"blind bytes")
    (new / "metadata" / "test" / f"{identity}.json").write_text("blind metadata", encoding="utf-8")
    receipt_path = new / "test_generation.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["identities"] = [identity]
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    assert api().seal_main(old, new, formal, source_hashes=source_hashes)["counts"]["test"] == 1
