"""The fresh five-hour authorization must not reopen the failed old stage."""

import pytest
from pathlib import Path
import json

from experiments import ppo_paired_advantage_20261013 as gate
from experiments import ppo_paired_advantage_run_20261013 as prior
from experiments import ppo_paired_advantage_retest_20261014 as retest
from experiments.critic_probe.trajectory import sha
from tests.day.test_ppo_paired_advantage_lifecycle_20261013 import _closed_pending_fixture


def test_new_scope_routes_run_and_deadline_then_restores_old_modules():
    old_run = prior.RUN
    old_epoch = prior.EPOCH
    old_gate_epoch = gate.EPOCH
    with retest.fresh_scope():
        assert prior.RUN == "ppo_paired_advantage_retest_20261014"
        assert prior.EPOCH == 1791908976
        assert prior.DEADLINE == 1791926976
        assert gate.EPOCH == prior.EPOCH
        assert gate.NO_NEW_COMPUTE == prior.NO_NEW_COMPUTE
        with pytest.raises(TimeoutError):
            prior.publication_gate(
                {"status": "verified_pending_exit", "complete": False,
                 "training_complete": True, "safety_verified": True,
                 "formal_data_modified": False, "blocks_completed": 6},
                observed_pid=7, owner_pid=7, observed_returncode=0,
                locks_clear=True, elapsed=17999, now=1791926976,
            )
    assert prior.RUN == old_run
    assert prior.EPOCH == old_epoch
    assert gate.EPOCH == old_gate_epoch


def test_fresh_window_requires_current_time_before_compute():
    assert retest.can_start_formal(1791908976 + 120) is True
    with pytest.raises(TimeoutError):
        retest.can_start_formal(1791926976 - 7100)


def test_prepare_reuses_sealed_gate_without_reopening_old_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(retest.time, "time", lambda: retest.EPOCH + 300)
    old_output = tmp_path / "results" / gate.RUN
    old_stage = tmp_path / "diagnostics" / gate.RUN
    new_stage = tmp_path / "diagnostics" / retest.RUN
    for directory in (old_output, old_stage, new_stage):
        directory.mkdir(parents=True)
    source = tmp_path / "experiments" / "frozen.py"
    training_input = tmp_path / "data" / "training.bin"
    for path in (source, training_input):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"frozen")
    for relative in (
        "experiments/ppo_paired_advantage_run_20261013.py",
        "tests/day/test_ppo_paired_advantage_run_20261013.py",
        "tests/day/test_ppo_paired_advantage_lifecycle_20261013.py",
        "experiments/ppo_progress_batch_probe_20261009.py",
        "experiments/ppo_progress_kernel_20261009.py",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"existing implementation")
    report = {"passed": True, "pairs": 48, "non_tie_pairs": 33,
              "informative_days": 9, "informative_scales": 3,
                  "test_days_read": False, "ect_filter_disabled": True,
              "source_sha256": {str(source): sha(source)},
              "input_sha256": {str(training_input): sha(training_input)}}
    (old_output / "gate_report.json").write_text(json.dumps(report), encoding="utf-8")
    for number in range(48):
        scale = (60, 80, 100)[number // 16]
        day = (number % 16) // 4
        row = {"instance_id": f"train-{scale}-{day:03d}", "scale": scale,
               "replicate": number % 4, "complete": True,
               "original_complete": True, "alternative_complete": True,
               "filtered_candidates": 0, "original_tardiness": 1.,
               "alternative_tardiness": 0. if number < 33 else 1.,
               "original_makespan": 100., "alternative_makespan": 100.}
        (old_output / f"gate-{number:03d}.json").write_text(json.dumps(row), encoding="utf-8")
    (old_output / "summary.json").write_text(
        json.dumps({"status": "failed_no_comparison", "complete": False,
                    "training_started": False, "formal_worker_sessions": 0,
                    "gate_report_sha256": sha(old_output / "gate_report.json")}),
        encoding="utf-8")
    (old_stage / "budget.json").write_text(
        json.dumps({"status": "failed_budget_before_formal", "complete": False,
                    "session_start_utc": None}), encoding="utf-8")
    (new_stage / "设计冻结.md").write_text("new independent design", encoding="utf-8")
    (new_stage / "budget.json").write_text(
        json.dumps({"epoch": retest.EPOCH, "deadline": retest.DEADLINE,
                    "limit_seconds": 18000, "status": "preparing",
                    "session_start_utc": None, "formal_worker_sessions": 0}),
        encoding="utf-8")
    frozen_old = {path: path.read_bytes() for path in old_output.iterdir()}
    retest.prepare(tmp_path)
    new_output = tmp_path / "results" / retest.RUN
    assert (new_output / "gate_report.json").read_bytes() == (old_output / "gate_report.json").read_bytes()
    summary = json.loads((new_output / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "gate_passed"
    assert summary["training_started"] is False
    assert summary["formal_worker_sessions"] == 0
    assert {path: path.read_bytes() for path in old_output.iterdir()} == frozen_old
    sources = json.loads((new_stage / "source_gate.json").read_text(encoding="utf-8"))
    assert str(old_output / "summary.json") in sources
    assert str(old_output / "gate-047.json") in sources
    with pytest.raises(FileExistsError):
        retest.prepare(tmp_path)
    row = json.loads((old_output / "gate-000.json").read_text(encoding="utf-8"))
    row["alternative_tardiness"] = row["original_tardiness"]
    (old_output / "gate-000.json").write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="gate.*row|report"):
        retest._validate_inherited_gate(old_output, report)


def test_worker_refuses_missing_real_exit_full_suite_gate_before_claim(tmp_path):
    output = tmp_path / "results" / retest.RUN
    stage = tmp_path / "diagnostics" / retest.RUN
    output.mkdir(parents=True)
    stage.mkdir(parents=True)
    (output / "summary.json").write_text(
        json.dumps({"status": "gate_passed", "training_started": False,
                    "complete": False}), encoding="utf-8")
    (stage / "source_gate.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="full.*suite"):
        retest.run_worker(tmp_path)
    assert not (output / "formal.claim").exists()
    assert json.loads((output / "summary.json").read_text(encoding="utf-8"))["training_started"] is False


def test_record_full_suite_exit_requires_actual_success_and_sealed_log(tmp_path, monkeypatch):
    monkeypatch.setattr(retest.time, "time", lambda: retest.EPOCH + 300)
    stage = tmp_path / "diagnostics" / retest.RUN
    stage.mkdir(parents=True)
    (stage / "source_gate.json").write_text("{}", encoding="utf-8")
    (stage / "budget.json").write_text(
        json.dumps({"epoch": retest.EPOCH, "deadline": retest.DEADLINE,
                    "limit_seconds": 18000, "status": "gate_passed",
                    "elapsed_seconds": 0}), encoding="utf-8")
    log = stage / "full_final.log"
    log.write_text("ACTUAL_PID=7\n927 passed, 3 skipped in 100.00s\n", encoding="utf-8")
    with pytest.raises(ValueError):
        retest.record_full_suite_exit(tmp_path, session=5, pid=7,
                                      returncode=1, log=log)
    with pytest.raises(ValueError):
        retest.record_full_suite_exit(tmp_path, session=5, pid=8,
                                      returncode=0, log=log)
    log.write_text("ACTUAL_PID=7\nCOMMAND=python -m pytest -q\n1 passed in 1.00s\n", encoding="utf-8")
    with pytest.raises(ValueError):
        retest.record_full_suite_exit(tmp_path, session=5, pid=7,
                                      returncode=0, log=log)
    log.write_text("ACTUAL_PID=7\nCOMMAND=python -m pytest -q\n927 passed, 3 skipped in 100.00s\n", encoding="utf-8")
    assert not (stage / "full_suite_gate.json").exists()
    result = retest.record_full_suite_exit(tmp_path, session=5, pid=7,
                                           returncode=0, log=log)
    assert result["actual_exit_verified"] is True
    assert result["log_sha256"] == sha(log)


def test_finish_refuses_unobserved_or_expired_worker_before_affirmative_claim(tmp_path, monkeypatch):
    output = tmp_path / "results" / retest.RUN
    output.mkdir(parents=True)
    with pytest.raises(ValueError):
        retest.finish(tmp_path, observed_session=5, observed_pid=7,
                      observed_returncode=None)
    assert not (output / "finalize.claim").exists()
    monkeypatch.setattr(retest.time, "time", lambda: retest.DEADLINE + 1)
    with pytest.raises((ValueError, TimeoutError)):
        retest.finish(tmp_path, observed_session=5, observed_pid=7,
                      observed_returncode=0)
    assert not (output / "finalize.claim").exists()


def _fresh_pending(tmp_path, monkeypatch):
    with retest.fresh_scope():
        output, stage = _closed_pending_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(retest.time, "time", lambda: retest.EPOCH + 5000)
    budget = json.loads((stage / "budget.json").read_text(encoding="utf-8"))
    budget.update(limit_seconds=18000, formal_worker_sessions=1)
    (stage / "budget.json").write_text(json.dumps(budget), encoding="utf-8")
    (stage / "source_gate.json").write_text("{}", encoding="utf-8")
    log = stage / "full_final.log"
    log.write_text("ACTUAL_PID=7\n927 passed, 3 skipped in 100.00s\n", encoding="utf-8")
    (stage / "full_suite_gate.json").write_text(json.dumps({
        "actual_exit_verified": True, "returncode": 0, "session": 5,
        "actual_pid": 7, "log_sha256": sha(log),
        "source_gate_sha256": sha(stage / "source_gate.json"),
    }), encoding="utf-8")
    return output, stage


def test_finish_retracts_if_fresh_budget_write_fails_after_old_publication(tmp_path, monkeypatch):
    output, stage = _fresh_pending(tmp_path, monkeypatch)
    original = retest.atomic_json
    failed = False

    def fail_once(path, data):
        nonlocal failed
        if not failed and Path(path) == stage / "budget.json" and data.get("complete") is True:
            failed = True
            raise OSError("simulated fresh-budget write failure")
        return original(path, data)

    monkeypatch.setattr(retest, "atomic_json", fail_once)
    with pytest.raises(OSError):
        retest.finish(tmp_path, observed_session=100, observed_pid=42,
                      observed_returncode=0)
    assert failed
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed_no_comparison"
    assert summary["complete"] is False
    assert "aggregate" not in summary
    assert json.loads((stage / "budget.json").read_text(encoding="utf-8"))["complete"] is False


@pytest.mark.parametrize("returncode,expired", [(1, False), (0, True)])
def test_finish_closes_pending_worker_for_bad_exit_or_expired_window(
        tmp_path, monkeypatch, returncode, expired):
    output, stage = _fresh_pending(tmp_path, monkeypatch)
    if expired:
        monkeypatch.setattr(retest.time, "time", lambda: retest.DEADLINE + 1)
    with pytest.raises((ValueError, TimeoutError)):
        retest.finish(tmp_path, observed_session=100, observed_pid=42,
                      observed_returncode=returncode)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed_no_comparison"
    assert summary["complete"] is False
    assert "aggregate" not in summary
