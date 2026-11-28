"""A stale historical manifest must never mask current-stage mutations."""

import hashlib
import importlib
from pathlib import Path

import pytest


def repair():
    return importlib.import_module("experiments.ppo_multistate_credit_repair_20261023")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def test_repair_has_separate_fixed_budget_and_binds_its_own_source(tmp_path):
    module = repair()
    assert module.runtime.RUN == "ppo_multistate_credit_repair_20261023"
    assert module.runtime.EPOCH == 1792719480
    assert module.runtime.DEADLINE == 1792748280
    assert module.runtime.NO_NEW_COMPUTE == 1792744680
    real = Path(__file__).resolve().parents[2]
    sources = module.runtime.source_paths(real)
    assert real / "experiments/ppo_multistate_credit_repair_20261023.py" in sources
    assert real / "tests/day/test_ppo_multistate_credit_repair_20261023.py" in sources


def test_named_source_exception_is_exact_and_other_mismatch_fails(tmp_path):
    module = repair()
    source = tmp_path / "tests" / "day" / "changed.py"
    source.parent.mkdir(parents=True)
    source.write_text("current\n", encoding="utf-8")
    row = {"path": "tests/day/changed.py", "sha256": "0" * 64}
    expected = {"tests/day/changed.py": digest(source)}
    accepted = module.verify_legacy_rows(
        tmp_path, [row], expected_count=1,
        changed_current=expected, absent_external={})
    assert accepted["changed"] == expected
    source.write_text("later mutation\n", encoding="utf-8")
    with pytest.raises(ValueError):
        module.verify_legacy_rows(tmp_path, [row], expected_count=1,
                                  changed_current=expected, absent_external={})
    with pytest.raises(ValueError):
        module.verify_legacy_rows(tmp_path, [row], expected_count=1,
                                  changed_current={}, absent_external={})
    with pytest.raises(ValueError):
        module.verify_legacy_rows(tmp_path, [row], expected_count=2,
                                  changed_current=expected, absent_external={})


def test_only_named_missing_external_is_accepted(tmp_path):
    module = repair()
    missing = tmp_path.parent / "missing-external.xls"
    row = {"path": str(missing), "sha256": "0" * 64}
    accepted = module.verify_legacy_rows(
        tmp_path, [row], expected_count=1, changed_current={},
        absent_external={str(missing): "0" * 64})
    assert accepted["missing"] == [str(missing)]
    with pytest.raises(ValueError):
        module.verify_legacy_rows(tmp_path, [row], expected_count=1,
                                  changed_current={}, absent_external={})
    internal = tmp_path / "missing-external.xls"
    with pytest.raises(ValueError):
        module.verify_legacy_rows(tmp_path, [{"path": str(internal), "sha256": "0" * 64}],
                                  expected_count=1, changed_current={},
                                  absent_external={str(missing): "0" * 64})
    alias = tmp_path.parent / "different" / missing.name
    with pytest.raises(ValueError):
        module.verify_legacy_rows(tmp_path, [{"path": str(alias), "sha256": "0" * 64}],
                                  expected_count=1, changed_current={},
                                  absent_external={str(missing): "0" * 64})
    with pytest.raises(ValueError):
        module.verify_legacy_rows(tmp_path, [{"path": str(missing), "sha256": "1" * 64}],
                                  expected_count=1, changed_current={},
                                  absent_external={str(missing): "0" * 64})


def test_duplicate_manifest_identity_is_rejected(tmp_path):
    module = repair()
    source = tmp_path / "protected.txt"
    source.write_text("protected", encoding="utf-8")
    row = {"path": "protected.txt", "sha256": digest(source)}
    with pytest.raises(ValueError, match="Duplicate"):
        module.verify_legacy_rows(tmp_path, [row, row], expected_count=2,
                                  changed_current={}, absent_external={})


def test_historical_manifest_hashes_are_pinned():
    module = repair()
    root = Path(__file__).resolve().parents[2]
    base = root / "snapshots/ppo_stage_20261006"
    assert set(module.MANIFEST_SHA256) == {
        "source_after_hashes.json", "protected_inputs_hashes.json", "parent_artifact_hashes.json"}
    for name, expected in module.MANIFEST_SHA256.items():
        assert digest(base / name) == expected
