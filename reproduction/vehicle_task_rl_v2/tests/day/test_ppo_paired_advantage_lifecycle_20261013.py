"""Ownership and evidence checks for the one-shot paired PPO worker."""

from threading import Event, Thread
from pathlib import Path

import pytest

from experiments import ppo_progress_batch_probe_20261009 as old
from experiments import ppo_paired_advantage_run_20261013 as run
from experiments.critic_probe.runner import atomic_json
from experiments.critic_probe.trajectory import sha
from tests.day.test_ppo_signal_kernel import day, fixture


def test_scoped_old_block_preserves_both_arms_paired_rows():
    parent, schema, _ = fixture(n=2)
    bank = (day("train-60-000", n=2),)
    evidence = {name: [] for name in run.NAMES}
    with run._scoped_old_pair_runtime(evidence):
        arms = run.make_arms(parent, schema)
        result = old.train_block(arms, bank, schema, (0,) * 16,
                                 seed=run.SEED, ordinal=0)
    assert result is not None
    assert all(len(evidence[name]) == 16 for name in run.NAMES)
    for name in run.NAMES:
        assert all(row["original_complete"] and row["alternative_complete"]
                   for row in evidence[name])
        assert [row["original_tardiness"] for row in evidence[name]] == result[name]["rollout_tardiness"]
        assert all("raw_advantage" in row and "alternative_action" in row
                   for row in evidence[name])


def test_formal_attempt_claim_prevents_second_worker_writing(tmp_path, monkeypatch):
    output = tmp_path / "results" / run.RUN
    output.mkdir(parents=True)
    atomic_json(output / "summary.json", {"status": "gate_passed",
                                          "training_started": False,
                                          "complete": False})
    stage = tmp_path / "diagnostics" / run.RUN
    stage.mkdir(parents=True)
    entered, release = Event(), Event()
    calls = []

    def slow_owned(root):
        calls.append(root)
        entered.set()
        assert release.wait(5)
        return 0

    monkeypatch.setattr(run, "_worker_owned", slow_owned)
    first = Thread(target=run.worker, args=(tmp_path,), daemon=True)
    first.start()
    assert entered.wait(5)
    before = sorted((p.relative_to(tmp_path), p.read_bytes())
                    for p in tmp_path.rglob("*") if p.is_file())
    with pytest.raises((FileExistsError, RuntimeError)):
        run.worker(tmp_path)
    after = sorted((p.relative_to(tmp_path), p.read_bytes())
                   for p in tmp_path.rglob("*") if p.is_file())
    assert after == before
    release.set()
    first.join(5)
    assert not first.is_alive()
    assert len(calls) == 1


def _endpoint(ids, tardiness=10., makespan=100.):
    rows = [{"instance_id": instance_id, "total_tardiness": tardiness,
             "makespan": makespan, "complete": True,
             "blocked_candidate_count": 0} for instance_id in ids]
    return {"days": rows, "total_tardiness": sum(row["total_tardiness"] for row in rows)}


def _closed_pending_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(run.time, "time", lambda: run.EPOCH + 5000)
    output = tmp_path / "results" / run.RUN
    stage = tmp_path / "diagnostics" / run.RUN
    output.mkdir(parents=True)
    stage.mkdir(parents=True)
    train_ids = [f"train-{scale}-{day_id:03d}" for scale in (60, 80, 100)
                 for day_id in range(4)]
    val_ids = [f"validation-{scale}-{day_id:03d}" for scale in (60, 80, 100)
               for day_id in range(2)]
    baseline = {"train": _endpoint(train_ids), "validation": _endpoint(val_ids)}
    report = {"initial": baseline, "test_days_read": False,
              "ect_filter_disabled": True,
              "paired_signal": {name: {"pairs": 96, "equal_first_action": 5,
                                       "nonzero_pairs": 80, "signal_variance": .25}
                                for name in run.NAMES},
              "arms": {name: {"train": _endpoint(train_ids, 9.),
                              "validation": _endpoint(val_ids, 9.)}
                       for name in run.NAMES}}
    atomic_json(output / "gain_report.json", report)
    receipt = {"owner_pid": 42, "blocks_completed": 6,
               "counts": {name: [8] * 12 for name in run.NAMES},
               "test_days_read": False, "ect_filter_disabled": True,
               "files": {str(output / "gain_report.json"): sha(output / "gain_report.json")},
               "source_hashes": {}, "old_source_hashes": {},
               "input_hashes": {}, "validation_hashes": {},
               "parent_finite66": True, "final_finite66": True}
    atomic_json(output / "verification_receipt.json", receipt)
    atomic_json(output / "summary.json",
                {"status": "verified_pending_exit", "complete": False,
                 "training_complete": True, "safety_verified": True,
                 "formal_data_modified": False, "blocks_completed": 6,
                 "receipt_sha256": sha(output / "verification_receipt.json")})
    atomic_json(stage / "worker_identity.json", {"actual_pid": 42})
    atomic_json(stage / "budget.json",
                {"epoch": run.EPOCH, "deadline": run.DEADLINE,
                 "elapsed_seconds": 5000, "session_start_utc": None,
                 "sessions": 1, "owner_pid": None, "complete": False,
                 "status": "pending_worker_exit"})
    return output, stage


def test_changed_receipt_hash_fails_closed(tmp_path, monkeypatch):
    output, stage = _closed_pending_fixture(tmp_path, monkeypatch)
    (output / "gain_report.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        run.finalize(tmp_path, observed_session=100, observed_pid=42,
                     observed_returncode=0)
    assert run._read(output / "summary.json")["status"] == "failed_no_comparison"
    assert run._read(stage / "budget.json")["complete"] is False


def test_unsafe_final_day_fails_closed(tmp_path, monkeypatch):
    output, stage = _closed_pending_fixture(tmp_path, monkeypatch)
    report = run._read(output / "gain_report.json")
    report["arms"]["treatment"]["validation"]["days"][0]["makespan"] = 721.
    atomic_json(output / "gain_report.json", report)
    receipt = run._read(output / "verification_receipt.json")
    receipt["files"][str(output / "gain_report.json")] = sha(output / "gain_report.json")
    atomic_json(output / "verification_receipt.json", receipt)
    summary = run._read(output / "summary.json")
    summary["receipt_sha256"] = sha(output / "verification_receipt.json")
    atomic_json(output / "summary.json", summary)
    with pytest.raises(ValueError):
        run.finalize(tmp_path, observed_session=100, observed_pid=42,
                     observed_returncode=0)
    assert run._read(output / "summary.json")["status"] == "failed_no_comparison"
    assert run._read(stage / "budget.json")["complete"] is False


@pytest.mark.parametrize("returncode,expired", [(1, False), (None, False), (0, True)])
def test_nonzero_exit_or_deadline_fails_closed(tmp_path, monkeypatch,
                                               returncode, expired):
    output, stage = _closed_pending_fixture(tmp_path, monkeypatch)
    if expired:
        monkeypatch.setattr(run.time, "time", lambda: run.DEADLINE + 1)
    with pytest.raises((ValueError, TimeoutError)):
        run.finalize(tmp_path, observed_session=100, observed_pid=42,
                     observed_returncode=returncode)
    assert run._read(output / "summary.json")["status"] == "failed_no_comparison"
    assert run._read(stage / "budget.json")["complete"] is False


def test_publication_io_error_reverts_affirmative_comparison(tmp_path, monkeypatch):
    output, stage = _closed_pending_fixture(tmp_path, monkeypatch)
    original = run.atomic_json
    failed = False

    def fail_once(path, data):
        nonlocal failed
        if not failed and str(path) == str(output / "summary.json") and data.get("complete") is True:
            failed = True
            raise OSError("simulated publication failure")
        return original(path, data)

    monkeypatch.setattr(run, "atomic_json", fail_once)
    with pytest.raises(OSError):
        run.finalize(tmp_path, observed_session=100, observed_pid=42,
                     observed_returncode=0)
    assert failed
    assert run._read(output / "summary.json")["status"] == "failed_no_comparison"
    assert run._read(stage / "budget.json")["complete"] is False


def test_owned_startup_failure_closes_budget_without_retry(tmp_path):
    output = tmp_path / "results" / run.RUN
    output.mkdir(parents=True)
    atomic_json(output / "summary.json", {"status": "gate_passed",
                                          "training_started": False,
                                          "complete": False})
    with pytest.raises(FileNotFoundError):
        run.worker(tmp_path)
    assert run._read(output / "summary.json")["status"] == "failed_no_comparison"
    assert run._read(tmp_path / "diagnostics" / run.RUN / "budget.json")["session_start_utc"] is None
    assert not (output / "formal.claim").exists()


def test_second_attempt_cannot_demote_completed_stage(tmp_path):
    output = tmp_path / "results" / run.RUN
    stage = tmp_path / "diagnostics" / run.RUN
    output.mkdir(parents=True)
    stage.mkdir(parents=True)
    atomic_json(output / "summary.json", {"status": "complete", "complete": True,
                                          "training_started": True,
                                          "aggregate": {"preserved": True}})
    atomic_json(stage / "budget.json", {"complete": True,
                                        "elapsed_seconds": 1000.,
                                        "session_start_utc": None})
    before_summary = (output / "summary.json").read_bytes()
    before_budget = (stage / "budget.json").read_bytes()
    with pytest.raises(FileExistsError):
        run.worker(tmp_path)
    assert (output / "summary.json").read_bytes() == before_summary
    assert (stage / "budget.json").read_bytes() == before_budget


def test_second_finalizer_cannot_demote_completed_stage(tmp_path, monkeypatch):
    output, stage = _closed_pending_fixture(tmp_path, monkeypatch)
    first = run.finalize(tmp_path, observed_session=100, observed_pid=42,
                         observed_returncode=0)
    assert first["complete"] is True
    before_summary = (output / "summary.json").read_bytes()
    before_budget = (stage / "budget.json").read_bytes()
    with pytest.raises(ValueError):
        run.finalize(tmp_path, observed_session=100, observed_pid=42,
                     observed_returncode=0)
    assert (output / "summary.json").read_bytes() == before_summary
    assert (stage / "budget.json").read_bytes() == before_budget


def test_finalizer_claim_cleanup_error_retracts_published_comparison(tmp_path, monkeypatch):
    output, stage = _closed_pending_fixture(tmp_path, monkeypatch)
    original_unlink = Path.unlink
    failed = False

    def fail_once(path, *args, **kwargs):
        nonlocal failed
        if not failed and path.name == "finalize.claim":
            failed = True
            raise OSError("simulated claim-cleanup failure")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_once)
    with pytest.raises(OSError):
        run.finalize(tmp_path, observed_session=100, observed_pid=42,
                     observed_returncode=0)
    assert failed
    summary = run._read(output / "summary.json")
    assert summary["status"] == "failed_no_comparison"
    assert "aggregate" not in summary
    assert run._read(stage / "budget.json")["complete"] is False


def test_worker_claim_cleanup_error_closes_without_comparison(tmp_path, monkeypatch):
    output = tmp_path / "results" / run.RUN
    output.mkdir(parents=True)
    atomic_json(output / "summary.json", {"status": "gate_passed",
                                          "training_started": False,
                                          "complete": False})
    monkeypatch.setattr(run, "_worker_owned", lambda root: 0)
    original_unlink = Path.unlink
    failed = False

    def fail_once(path, *args, **kwargs):
        nonlocal failed
        if not failed and path.name == "formal.claim":
            failed = True
            raise OSError("simulated worker-claim cleanup failure")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_once)
    with pytest.raises(OSError):
        run.worker(tmp_path)
    assert failed
    assert run._read(output / "summary.json")["status"] == "failed_no_comparison"
    assert run._read(tmp_path / "diagnostics" / run.RUN / "budget.json")["complete"] is False
