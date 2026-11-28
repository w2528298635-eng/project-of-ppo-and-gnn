"""A lost generator session may continue only from a verified TRAIN prefix."""

import hashlib
import json
import pickle

import pytest

from tests.rebuild.test_v3_pilot import fixture_protocol, fixture_source
from vehicle_task_rl.rebuild.v3_formal import make_formal_day, recover_train_prefix


def seal_one(tmp_path):
    source, pilot = fixture_source(), fixture_protocol()
    formal = {"cohorts": {"train": {"count": 2, "seed": pilot["seed"]}},
              "task_counts": [2], "scenarios": ["regular"]}
    output = tmp_path / "v3"
    (output / "instances/train").mkdir(parents=True)
    (output / "metadata/train").mkdir(parents=True)
    day, trace, verdict = make_formal_day(source, pilot, cohort="train", scale=2,
                                          scenario="regular", slot=0, attempt=0)
    name = day.instance_id
    (output / "instances/train" / f"{name}.pkl").write_bytes(pickle.dumps(day, protocol=5))
    from vehicle_task_rl.rebuild.v3_formal import complete_day_signature
    signature = complete_day_signature(day, trace)
    metadata = {"instance_id": name, "cohort": "train", "trace": trace,
                "signature_sha256": signature, "witness_rule": verdict["witness_rule"],
                "witness_action_pairs_sha256": verdict["witness_action_pairs_sha256"],
                "construction_witness_within_720": True,
                "formal_protocol_sha256": "frozen",
                "reference_rule_metrics": verdict["baseline_metrics"]}
    (output / "metadata/train" / f"{name}.json").write_text(
        json.dumps(metadata), encoding="utf-8")
    (output / "template_pools.json").write_text(
        json.dumps({"formal_protocol_sha256": "frozen", "iid_template_ids": ["template"],
                    "ood_template_ids": [], "source_provenance": {}}), encoding="utf-8")
    (output / "progress.json").write_text(
        json.dumps({"status": "in_progress", "accepted_count": 1,
                    "attempt_count": 1}), encoding="utf-8")
    return output, formal, source, pilot


def test_verified_train_prefix_is_reconstructed_without_reset(tmp_path):
    output, formal, source, pilot = seal_one(tmp_path)
    state = recover_train_prefix(output, formal, source, pilot, "frozen")
    assert len(state["records"]) == 1
    assert len(state["attempts"]) == 1
    assert state["moments"].finish()["fit_day_count"] == 1
    assert state["completed_ids"] == {"v3-train-2-regular-000000-00"}


def test_recovery_rejects_tampered_existing_day(tmp_path):
    output, formal, source, pilot = seal_one(tmp_path)
    path = next((output / "instances/train").glob("*.pkl"))
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="replay"):
        recover_train_prefix(output, formal, source, pilot, "frozen")


def test_recovery_rejects_unsealed_test_content(tmp_path):
    output, formal, source, pilot = seal_one(tmp_path)
    (output / "instances/test").mkdir()
    (output / "instances/test" / "orphan.pkl").write_bytes(b"x")
    with pytest.raises(ValueError, match="TRAIN-only"):
        recover_train_prefix(output, formal, source, pilot, "frozen")
