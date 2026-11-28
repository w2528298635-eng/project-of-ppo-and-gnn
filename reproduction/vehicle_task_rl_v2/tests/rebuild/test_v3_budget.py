"""Stage B2 must keep the failed B charge and close its own time ledger."""

import json

import pytest

from experiments import ppo_rebuild_v3_formal_20261108 as runner


def budget():
    return {
        "status": "active", "stage": "B2", "active_elapsed_seconds": 96082,
        "active_limit_seconds": 345600, "stage_active_elapsed_seconds": 0,
        "stage_limits_seconds": {"B": 43200, "B2": 21600},
        "calendar_deadline_utc_epoch": 500000,
        "sessions": [
            {"stage": "B", "start_utc_epoch": 1, "end_utc_epoch": 94409,
             "elapsed_seconds": 94408, "reason": "failed"},
            {"stage": "B2", "start_utc_epoch": 100000, "end_utc_epoch": None,
             "elapsed_seconds": None, "reason": "approved"},
        ],
    }


def test_b2_budget_accepts_fresh_session_and_rejects_old_b(monkeypatch):
    monkeypatch.setattr(runner.time, "time", lambda: 101000)
    runner.budget_check(budget())
    stale = budget()
    stale["stage"] = "B"
    with pytest.raises(TimeoutError):
        runner.budget_check(stale)


def test_b2_budget_stops_before_safety_tail(monkeypatch):
    monkeypatch.setattr(runner.time, "time", lambda: 119800)
    with pytest.raises(TimeoutError):
        runner.budget_check(budget())


def test_b2_close_preserves_old_charge_and_marks_success(tmp_path, monkeypatch):
    path = tmp_path / "budget.json"
    initial = budget()
    path.write_text(json.dumps(initial), encoding="utf-8")
    monkeypatch.setattr(runner.time, "time", lambda: 101000)
    closed = runner.close_budget(tmp_path, success=True)
    assert closed["status"] == "stage_b_complete"
    assert closed["active_elapsed_seconds"] == 97082
    assert closed["stage_active_elapsed_seconds"] == 1000
    assert closed["sessions"][0] == initial["sessions"][0]
    assert closed["sessions"][1]["end_utc_epoch"] == 101000
    assert closed["sessions"][1]["elapsed_seconds"] == 1000
    assert json.loads(path.read_text(encoding="utf-8")) == closed


def test_b2_close_records_failure_or_expired_success_as_failure(tmp_path, monkeypatch):
    path = tmp_path / "budget.json"
    path.write_text(json.dumps(budget()), encoding="utf-8")
    monkeypatch.setattr(runner.time, "time", lambda: 101000)
    failed = runner.close_budget(tmp_path, success=False)
    assert failed["status"] == "failed_stage_b2"
    assert failed["active_elapsed_seconds"] == 97082
    path.write_text(json.dumps(budget()), encoding="utf-8")
    monkeypatch.setattr(runner.time, "time", lambda: 121600)
    expired = runner.close_budget(tmp_path, success=True)
    assert expired["status"] == "failed_stage_budget"
    assert expired["active_elapsed_seconds"] == 117682
