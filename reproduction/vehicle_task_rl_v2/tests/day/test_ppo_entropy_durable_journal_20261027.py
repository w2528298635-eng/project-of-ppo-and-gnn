"""Crash-safe update commits for the new entropy comparison."""

from importlib import import_module
import hashlib
import json

import pytest
import torch


def _weights():
    return {f"parameter_{index:02d}": torch.tensor([float(index)])
            for index in range(66)}


def _initial(journal, folder):
    counts = [0] * 300
    return journal.commit_update(
        folder, update=0, previous_sha256="0" * 64,
        receipt={"run": "new-control", "update": 0, "indices": [],
                 "counts": counts, "previous_sha256": "0" * 64},
        model_state=_weights(), optimizer_state={"state": {}, "param_groups": []},
        exposure=counts)


def _first_update(journal, folder, initial):
    counts = [1 if index < 16 else 0 for index in range(300)]
    return journal.commit_update(
        folder, update=1, previous_sha256=initial["generation_sha256"],
        receipt={"run": "new-control", "update": 1,
                 "indices": list(range(16)), "counts": counts,
                 "previous_sha256": initial["generation_sha256"]},
        model_state=_weights(), optimizer_state={"state": {}, "param_groups": []},
        exposure=counts)


def test_initial_commit_round_trips_finite_state_and_zero_exposure(tmp_path):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    receipt = {"run": "new-control", "update": 0, "indices": [],
               "counts": [0] * 300, "previous_sha256": "0" * 64}

    committed = journal.commit_update(
        tmp_path, update=0, previous_sha256="0" * 64,
        receipt=receipt, model_state=_weights(),
        optimizer_state={"state": {}, "param_groups": []},
        exposure=[0] * 300)
    restored = journal.load_committed(
        tmp_path, expected_run="new-control", expected_schedule=tuple(range(16)))

    assert committed["update"] == restored["update"] == 0
    assert committed["generation_sha256"] == restored["generation_sha256"]
    assert restored["exposure"] == [0] * 300
    assert len(restored["state"]["model_state"]) == 66
    assert all(torch.equal(restored["state"]["model_state"][name], value)
               for name, value in _weights().items())


def test_committed_exposure_must_match_frozen_schedule(tmp_path):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    initial = _initial(journal, tmp_path)
    _first_update(journal, tmp_path, initial)

    with pytest.raises(ValueError, match="exposure"):
        journal.load_committed(
            tmp_path, expected_run="new-control",
            expected_schedule=tuple(range(16, 32)))


def test_chain_rejects_missing_predecessor_even_when_latest_is_valid(tmp_path):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    initial = _initial(journal, tmp_path)
    latest = _first_update(journal, tmp_path, initial)
    assert journal.verify_chain(
        tmp_path, expected_run="new-control",
        expected_schedule=tuple(range(16)), through=1
    )["generation_sha256"] == latest["generation_sha256"]

    (tmp_path / initial["manifest"]["generation"] / "manifest.json").unlink()

    with pytest.raises(ValueError, match="chain"):
        journal.verify_chain(
            tmp_path, expected_run="new-control",
            expected_schedule=tuple(range(16)), through=1)


def test_committed_state_requires_all_rng_generators(tmp_path):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    initial = _initial(journal, tmp_path)
    folder = tmp_path / initial["manifest"]["generation"]
    state_path = folder / "state.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    del state["python_rng_state"]
    torch.save(state, state_path)
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["state_sha256"] = hashlib.sha256(state_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    pointer_path = tmp_path / "latest.json"
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    pointer["generation_sha256"] = hashlib.sha256(
        manifest_path.read_bytes()).hexdigest()
    pointer_path.write_text(json.dumps(pointer), encoding="utf-8")

    with pytest.raises(ValueError, match="random"):
        journal.load_committed(
            tmp_path, expected_run="new-control",
            expected_schedule=tuple(range(16)))


def test_new_commit_refuses_a_broken_prior_chain(tmp_path):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    initial = _initial(journal, tmp_path)
    previous = _first_update(journal, tmp_path, initial)
    (tmp_path / initial["manifest"]["generation"] / "manifest.json").unlink()
    counts = [1 if index < 32 else 0 for index in range(300)]

    with pytest.raises(ValueError, match="chain"):
        journal.commit_update(
            tmp_path, update=2, previous_sha256=previous["generation_sha256"],
            receipt={"run": "new-control", "update": 2,
                     "indices": list(range(16, 32)), "counts": counts,
                     "previous_sha256": previous["generation_sha256"]},
            model_state=_weights(),
            optimizer_state={"state": {}, "param_groups": []},
            exposure=counts)


def test_commit_rejects_exposure_not_implied_by_its_sixteen_indices(tmp_path):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    initial = _initial(journal, tmp_path)
    wrong_counts = [1 if index < 16 else 0 for index in range(300)]

    with pytest.raises(ValueError, match="exposure"):
        journal.commit_update(
            tmp_path, update=1,
            previous_sha256=initial["generation_sha256"],
            receipt={"run": "new-control", "update": 1,
                     "indices": list(range(16, 32)), "counts": wrong_counts,
                     "previous_sha256": initial["generation_sha256"]},
            model_state=_weights(),
            optimizer_state={"state": {}, "param_groups": []},
            exposure=wrong_counts)


def test_failed_pointer_publication_leaves_prior_commit_reachable(tmp_path, monkeypatch):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    initial = _initial(journal, tmp_path)
    counts = [1 if index < 16 else 0 for index in range(300)]

    with monkeypatch.context() as patcher:
        patcher.setattr(journal.os, "replace", lambda source, target: (_ for _ in ()).throw(
            OSError("injected pointer publication failure")))
        with pytest.raises(OSError, match="publication failure"):
            journal.commit_update(
                tmp_path, update=1,
                previous_sha256=initial["generation_sha256"],
                receipt={"run": "new-control", "update": 1,
                         "indices": list(range(16)), "counts": counts,
                         "previous_sha256": initial["generation_sha256"]},
                model_state=_weights(),
                optimizer_state={"state": {}, "param_groups": []},
                exposure=counts)

    assert journal.load_committed(
        tmp_path, expected_run="new-control",
        expected_schedule=tuple(range(16)))["update"] == 0
    assert len(list(tmp_path.glob("generation-0001-*"))) == 1


def test_published_update_cannot_be_repeated_after_restart(tmp_path):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    initial = _initial(journal, tmp_path)
    first = _first_update(journal, tmp_path, initial)
    counts = [1 if index < 16 else 0 for index in range(300)]

    with pytest.raises(ValueError, match="predecessor"):
        journal.commit_update(
            tmp_path, update=1,
            previous_sha256=initial["generation_sha256"],
            receipt={"run": "new-control", "update": 1,
                     "indices": list(range(16)), "counts": counts,
                     "previous_sha256": initial["generation_sha256"]},
            model_state=_weights(),
            optimizer_state={"state": {}, "param_groups": []},
            exposure=counts)
    assert journal.load_committed(
        tmp_path, expected_run="new-control",
        expected_schedule=tuple(range(16)))["generation_sha256"] == first[
            "generation_sha256"]


def test_corrupt_checkpoint_bytes_never_fall_back_to_an_older_update(tmp_path):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    initial = _initial(journal, tmp_path)
    first = _first_update(journal, tmp_path, initial)
    (tmp_path / first["manifest"]["generation"] / "state.pt").write_bytes(b"broken")

    with pytest.raises(ValueError, match="checksum"):
        journal.load_committed(
            tmp_path, expected_run="new-control",
            expected_schedule=tuple(range(16)))


def test_selection_can_load_only_a_reachable_committed_generation(tmp_path):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    initial = _initial(journal, tmp_path)
    _first_update(journal, tmp_path, initial)

    chosen = journal.load_at_update(
        tmp_path, expected_run="new-control",
        expected_schedule=tuple(range(16)), update=0,
        expected_sha256=initial["generation_sha256"])

    assert chosen["update"] == 0
    assert chosen["generation_sha256"] == initial["generation_sha256"]
    assert journal.load_at_update(
        tmp_path, expected_run="new-control",
        expected_schedule=tuple(range(16)), update=0
    )["generation_sha256"] == initial["generation_sha256"]
    with pytest.raises(ValueError, match="generation"):
        journal.load_at_update(
            tmp_path, expected_run="new-control",
            expected_schedule=tuple(range(16)), update=0,
            expected_sha256="f" * 64)


def test_nonfinite_optimizer_moment_is_not_published(tmp_path):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    bad_optimizer = {"state": {0: {"exp_avg": torch.tensor([float("nan")])}},
                     "param_groups": []}
    with pytest.raises(ValueError, match="finite"):
        journal.commit_update(
            tmp_path, update=0, previous_sha256="0" * 64,
            receipt={"run": "new-control", "update": 0, "indices": [],
                     "counts": [0] * 300, "previous_sha256": "0" * 64},
            model_state=_weights(), optimizer_state=bad_optimizer,
            exposure=[0] * 300)
    assert not (tmp_path / "latest.json").exists()
