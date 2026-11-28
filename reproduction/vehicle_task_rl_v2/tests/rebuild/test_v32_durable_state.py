import json

import numpy as np
import pytest
import torch

from vehicle_task_rl.rebuild.v32_durable_state import (
    append_missing_rows,
    capture_rng,
    exclusive_run_lock,
    load_checkpoint,
    restore_rng,
    save_checkpoint,
    validate_bundle,
    verify_journal,
)


def _bundle(update):
    return {"seed": 7, "update": update, "manifest_sha": "manifest",
            "source_sha": "source", "rng": {"sampling": {}},
            "models": {arm: {} for arm in "ABCD"},
            "optimizers": {arm: {} for arm in "ABCD"},
            "rows": [{"seed": 7, "update": update, "arm": arm}
                     for arm in "ABCD"]}


def test_checkpoint_recovers_mirrored_complete_update_after_latest_corrupts(tmp_path):
    directory = tmp_path / "seed-7"
    first = _bundle(1)
    first["models"]["A"] = {"weight": torch.tensor([1.0])}
    second = _bundle(2)
    second["models"]["A"] = {"weight": torch.tensor([2.0])}
    save_checkpoint(directory, first)
    save_checkpoint(directory, second)
    (directory / "latest.pt").write_bytes(b"broken checkpoint")

    loaded = load_checkpoint(directory, seed=7, manifest_sha="manifest",
                             source_sha="source")

    assert loaded["update"] == 2
    torch.testing.assert_close(loaded["models"]["A"]["weight"], torch.tensor([2.0]))
    rows = [{"seed": 7, "update": 2, "arm": arm} for arm in "ABCD"]
    journal = tmp_path / "updates.jsonl"
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows),
                       encoding="utf-8")
    append_missing_rows(journal, rows, checkpoint_seed=7,
                        checkpoint_update=loaded["update"])


def test_checkpoint_rejects_mismatched_dataset_or_source(tmp_path):
    directory = tmp_path / "seed-7"
    save_checkpoint(directory, _bundle(1))

    with pytest.raises(ValueError, match="identity"):
        load_checkpoint(directory, seed=7, manifest_sha="other",
                        source_sha="source")


def test_rng_snapshot_restores_next_sampling_and_actor_action():
    sampling = np.random.default_rng(5)
    optim = {"A": np.random.default_rng(6)}
    actor = {"A": torch.Generator().manual_seed(7)}
    expected_state = capture_rng(sampling, actor, optim)
    expected_sample = int(sampling.integers(0, 100000))
    expected_optim = int(optim["A"].integers(0, 100000))
    expected_actor = float(torch.rand((), generator=actor["A"]))
    sampling.integers(0, 100000)
    optim["A"].integers(0, 100000)
    torch.rand((), generator=actor["A"])

    restore_rng(expected_state, sampling, actor, optim)

    assert int(sampling.integers(0, 100000)) == expected_sample
    assert int(optim["A"].integers(0, 100000)) == expected_optim
    assert float(torch.rand((), generator=actor["A"])) == expected_actor


def test_journal_recovery_fills_only_missing_arm_rows(tmp_path):
    journal = tmp_path / "updates.jsonl"
    rows = [{"seed": 7, "update": 2, "arm": arm} for arm in "ABCD"]
    journal.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")

    append_missing_rows(journal, rows, checkpoint_seed=7,
                        checkpoint_update=2)
    append_missing_rows(journal, rows, checkpoint_seed=7,
                        checkpoint_update=2)

    actual = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    assert actual == rows


def test_journal_rejects_rows_ahead_of_checkpoint(tmp_path):
    journal = tmp_path / "updates.jsonl"
    journal.write_text('{"seed":7,"update":3,"arm":"A"}\n',
                       encoding="utf-8")
    with pytest.raises(ValueError, match="ahead"):
        append_missing_rows(journal, [{"seed": 7, "update": 2, "arm": "A"}],
                            checkpoint_seed=7, checkpoint_update=2)


def test_journal_recovery_handles_valid_final_line_without_newline(tmp_path):
    journal = tmp_path / "updates.jsonl"
    rows = [{"seed": 7, "update": 2, "arm": arm} for arm in "ABCD"]
    journal.write_text(json.dumps(rows[0]), encoding="utf-8")

    append_missing_rows(journal, rows, checkpoint_seed=7,
                        checkpoint_update=2)

    assert [json.loads(line) for line in journal.read_text(
        encoding="utf-8").splitlines()] == rows


def test_lock_releases_after_owner_exits_and_rejects_overlap(tmp_path):
    path = tmp_path / "run.lock"
    with exclusive_run_lock(path):
        with pytest.raises(RuntimeError, match="already running"):
            with exclusive_run_lock(path):
                pass
    with exclusive_run_lock(path):
        assert path.exists()


def test_bundle_requires_all_four_arm_states_and_rows():
    bundle = {"seed": 7, "update": 1,
              "models": {arm: {} for arm in "ABCD"},
              "optimizers": {arm: {} for arm in "ABCD"},
              "rows": [{"seed": 7, "update": 1, "arm": arm}
                       for arm in "ABCD"], "rng": {"sampling": {}}}
    validate_bundle(bundle)
    bundle["rows"].pop()
    with pytest.raises(ValueError, match="four arms"):
        validate_bundle(bundle)


def test_journal_verification_requires_contiguous_four_arm_history(tmp_path):
    journal = tmp_path / "updates.jsonl"
    rows = [{"seed": 7, "update": update, "arm": arm}
            for update in (1, 2) for arm in "ABCD"]
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows),
                       encoding="utf-8")
    verify_journal(journal, {7: 2})
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows
                               if not (row["update"] == 1 and row["arm"] == "B")),
                       encoding="utf-8")
    with pytest.raises(ValueError, match="contiguous"):
        verify_journal(journal, {7: 2})
