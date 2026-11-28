"""B3 charges its own fixed wall-clock window without rewriting B/B2."""

import json

import pytest


def runner():
    from experiments import ppo_rebuild_v31_main_20261110
    return ppo_rebuild_v31_main_20261110


def budget():
    return {"status": "active", "stage": "B3", "active_elapsed_seconds": 103920,
            "active_limit_seconds": 345600, "stage_active_elapsed_seconds": 0,
            "stage_limits_seconds": {"B": 43200, "B2": 21600, "B3": 21600},
            "calendar_deadline_utc_epoch": 500000,
            "sessions": [
                {"stage": "B", "start_utc_epoch": 1, "end_utc_epoch": 94409,
                 "elapsed_seconds": 94408},
                {"stage": "B2", "start_utc_epoch": 100, "end_utc_epoch": 7938,
                 "elapsed_seconds": 7838},
                {"stage": "B3", "start_utc_epoch": 100000,
                 "end_utc_epoch": None, "elapsed_seconds": None}]}


def test_b3_budget_accepts_then_stops_at_safety_tail(monkeypatch):
    monkeypatch.setattr(runner().time, "time", lambda: 101000)
    runner().budget_check(budget())
    monkeypatch.setattr(runner().time, "time", lambda: 119800)
    with pytest.raises(TimeoutError, match="B3"):
        runner().budget_check(budget())


def test_b3_success_requires_manifest_and_pilot_and_keeps_old_sessions(tmp_path, monkeypatch):
    initial = budget()
    path = tmp_path / "budget.json"
    path.write_text(json.dumps(initial), encoding="utf-8")
    monkeypatch.setattr(runner().time, "time", lambda: 101000)
    failed = runner().close_budget(tmp_path, success=True)
    assert failed["status"] == "failed_stage_b3"
    path.write_text(json.dumps(initial), encoding="utf-8")
    (tmp_path / "v31_manifest_receipt.json").write_text(json.dumps({
        "complete": True, "counts": {"train": 3000, "development": 150,
                                     "confirmation": 150, "test": 300}}), encoding="utf-8")
    (tmp_path / "v31_ood_pilot.json").write_text(json.dumps({
        "candidate_count": 180}), encoding="utf-8")
    closed = runner().close_budget(tmp_path, success=True)
    assert closed["status"] == "stage_b3_complete"
    assert closed["active_elapsed_seconds"] == 104920
    assert closed["sessions"][:-1] == initial["sessions"][:-1]
    assert closed["sessions"][-1]["elapsed_seconds"] == 1000


def test_b3_failure_or_expired_success_never_mark_complete(tmp_path, monkeypatch):
    initial = budget()
    path = tmp_path / "budget.json"
    path.write_text(json.dumps(initial), encoding="utf-8")
    monkeypatch.setattr(runner().time, "time", lambda: 101000)
    assert runner().close_budget(tmp_path, success=False)["status"] == "failed_stage_b3"
    path.write_text(json.dumps(initial), encoding="utf-8")
    monkeypatch.setattr(runner().time, "time", lambda: 121600)
    assert runner().close_budget(tmp_path, success=True)["status"] == "failed_stage_budget"
