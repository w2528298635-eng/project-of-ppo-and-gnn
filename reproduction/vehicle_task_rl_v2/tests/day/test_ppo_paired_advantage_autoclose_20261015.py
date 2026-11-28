"""The new supervisor must not publish on a launcher-only or forced exit."""

import pytest
import json
import os
import sys

from experiments import ppo_paired_advantage_autoclose_20261015 as run
from experiments import ppo_paired_advantage_run_20261013 as prior
from tests.day.test_ppo_paired_advantage_lifecycle_20261013 import _closed_pending_fixture
from experiments.critic_probe.runner import atomic_json
from experiments.owned_windows_process_20261012 import execute_owned


def test_owned_exit_requires_actual_and_launcher_zero_with_clean_descendants():
    proof = dict(owner_pid=4312, owner_exited=True, actual_returncode=0,
                 launcher_returncode=0, returncode=0, descendants_exited=True,
                 descendant_cleanup_required=False, timed_out=False)
    assert run.validate_owned_exit(proof, expected_pid=4312) == 4312
    for broken in (
        dict(proof, owner_pid=999), dict(proof, actual_returncode=1),
        dict(proof, launcher_returncode=1), dict(proof, descendants_exited=False),
        dict(proof, descendant_cleanup_required=True), dict(proof, timed_out=True),
    ):
        with pytest.raises((ValueError, RuntimeError)):
            run.validate_owned_exit(broken, expected_pid=4312)


def test_window_rejects_formal_start_with_less_than_two_hours():
    assert run.can_start_formal(run.EPOCH + 600)
    with pytest.raises(TimeoutError):
        run.can_start_formal(run.DEADLINE - 7199)


def test_historical_suite_cannot_cover_changed_core_hash(tmp_path):
    source = tmp_path / "core.py"
    source.write_text("original", encoding="utf-8")
    proof = {str(source): run.sha(source)}
    run.verify_unchanged_core(proof)
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError):
        run.verify_unchanged_core(proof)


def test_owned_exit_immediately_publishes_verified_pending_worker(tmp_path, monkeypatch):
    with run.fresh_scope():
        output, stage = _closed_pending_fixture(tmp_path, monkeypatch)
        proof = dict(owner_pid=42, owner_exited=True, actual_returncode=0,
                     launcher_returncode=0, returncode=0, descendants_exited=True,
                     descendant_cleanup_required=False, timed_out=False)
        result = run.finalize_owned(tmp_path, proof, observed_session=100)
        assert result["complete"] is True
        summary = prior._read(output / "summary.json")
        budget = prior._read(stage / "budget.json")
        assert summary["complete"] is True and summary["owner_exit_verified"] is True
        assert summary["aggregate"]["single_seed_only"] is True
        assert budget["complete"] is True and budget["limit_seconds"] == 18000
        assert budget["session_start_utc"] is None


def test_nonzero_owned_exit_fails_closed_without_aggregate(tmp_path, monkeypatch):
    with run.fresh_scope():
        output, stage = _closed_pending_fixture(tmp_path, monkeypatch)
        proof = dict(owner_pid=42, owner_exited=True, actual_returncode=1,
                     launcher_returncode=1, returncode=1, descendants_exited=True,
                     descendant_cleanup_required=False, timed_out=False)
        with pytest.raises(ValueError):
            run.finalize_owned(tmp_path, proof, observed_session=100)
        summary = prior._read(output / "summary.json")
        assert summary["complete"] is False
        assert "aggregate" not in summary
        assert prior._read(stage / "budget.json")["session_start_utc"] is None


def test_prepare_seals_historical_suite_without_claiming_it_tested_new_code(
        tmp_path, monkeypatch):
    previous = tmp_path / "diagnostics/ppo_paired_advantage_retest_20261014"
    stage = tmp_path / "diagnostics" / run.RUN
    output = tmp_path / "results" / run.RUN
    previous.mkdir(parents=True)
    stage.mkdir(parents=True)
    output.mkdir(parents=True)
    (tmp_path / "results/ppo_paired_advantage_retest_20261014").mkdir(parents=True)
    core = tmp_path / "core.py"
    core.write_text("original", encoding="utf-8")
    atomic_json(previous / "source_gate.json", {str(core): run.sha(core)})
    (previous / "full_final.log").write_text(
        "ACTUAL_PID=25136\nCOMMAND=python -m pytest -q\n"
        "949 passed, 3 skipped, 14 warnings in 2688.77s\n", encoding="utf-8")
    atomic_json(tmp_path / "results/ppo_paired_advantage_retest_20261014/summary.json",
                {"status": "failed_no_comparison", "complete": False,
                 "formal_worker_sessions": 0,
                 "full_suite_observed_session": 58651, "full_suite_actual_pid": 25136,
                 "full_suite_actual_returncode": 0,
                 "full_suite_result": "949 passed, 3 skipped, 14 warnings in 2688.77s"})

    def prepared(_root):
        from experiments import ppo_paired_advantage_20261013 as inherited_gate
        assert inherited_gate.RUN == "ppo_paired_advantage_20261013"
        assert run.retest.RUN == run.RUN
        atomic_json(stage / "source_gate.json", {str(core): run.sha(core)})
        atomic_json(output / "summary.json", {"status": "gate_passed"})

    monkeypatch.setattr(run.retest, "prepare", prepared)
    run.prepare_stage(tmp_path)
    history = prior._read(stage / "historical_core_gate.json")
    sources = prior._read(stage / "source_gate.json")
    assert history["historical_exit0"] is True
    assert history["new_coordinator_covered_by_full_suite"] is False
    assert str(core) in sources
    assert str(run.Path(run.__file__).resolve()) in sources
    assert str(run.Path(run.__file__).resolve().parents[1] /
               "tests/day/test_ppo_paired_advantage_autoclose_20261015.py") in sources
    assert str(stage / "historical_core_gate.json") in sources


def test_supervisor_waits_owned_exit_then_publishes_and_clears_claim(tmp_path, monkeypatch):
    stage = tmp_path / "diagnostics" / run.RUN
    output = tmp_path / "results" / run.RUN
    stage.mkdir(parents=True)
    output.mkdir(parents=True)
    atomic_json(stage / "budget.json", {"status": "gate_passed", "epoch": run.EPOCH,
                                        "deadline": run.DEADLINE, "formal_worker_sessions": 0,
                                        "session_start_utc": None})
    atomic_json(output / "summary.json", {"status": "gate_passed", "complete": False,
                                         "training_started": False})
    monkeypatch.setattr(run.time, "time", lambda: run.EPOCH + 700)
    monkeypatch.setattr(run, "verify_prepared", lambda root: True)
    events = []

    def owned(root, command, **kwargs):
        events.append("owned_wait")
        assert (stage / "coordinator.claim").exists()
        atomic_json(stage / "worker_identity.json", {"actual_pid": 42})
        return dict(owner_pid=42, owner_exited=True, actual_returncode=0,
                    launcher_returncode=0, returncode=0, descendants_exited=True,
                    descendant_cleanup_required=False, timed_out=False)

    def finalize(root, proof, *, observed_session):
        events.append("finalize")
        assert proof["owner_pid"] == 42
        atomic_json(output / "summary.json", {"complete": True, "status": "complete"})
        atomic_json(stage / "budget.json", {"complete": True, "status": "complete",
                                            "session_start_utc": None, "elapsed_seconds": 710})
        return {"complete": True}

    monkeypatch.setattr(run, "execute_owned", owned)
    monkeypatch.setattr(run, "finalize_owned", finalize)
    assert run.coordinate(tmp_path) == 0
    assert events == ["owned_wait", "finalize"]
    assert prior._read(stage / "coordinator_terminal.json")["returncode"] == 0
    assert not (stage / "coordinator.claim").exists()


def test_second_supervisor_never_starts_another_worker(tmp_path, monkeypatch):
    stage = tmp_path / "diagnostics" / run.RUN
    output = tmp_path / "results" / run.RUN
    stage.mkdir(parents=True)
    output.mkdir(parents=True)
    atomic_json(stage / "budget.json", {"status": "gate_passed", "epoch": run.EPOCH,
                                        "deadline": run.DEADLINE, "formal_worker_sessions": 1,
                                        "session_start_utc": None})
    atomic_json(output / "summary.json", {"status": "gate_passed", "complete": False,
                                         "training_started": False})
    monkeypatch.setattr(run.time, "time", lambda: run.EPOCH + 700)
    monkeypatch.setattr(run, "verify_prepared", lambda root: True)
    monkeypatch.setattr(run, "execute_owned", lambda *a, **k: pytest.fail("second launch"))
    with pytest.raises(FileExistsError):
        run.coordinate(tmp_path)


def test_root_ack_requires_actual_coordinator_exit_and_closes_final_flag(
        tmp_path, monkeypatch):
    stage = tmp_path / "diagnostics" / run.RUN
    output = tmp_path / "results" / run.RUN
    stage.mkdir(parents=True)
    output.mkdir(parents=True)
    atomic_json(stage / "budget.json", {"epoch": run.EPOCH, "deadline": run.DEADLINE,
                                        "limit_seconds": 18000, "elapsed_seconds": 5000,
                                        "complete": True, "session_start_utc": None})
    atomic_json(output / "summary.json", {"complete": True,
                                         "coordinator_exit_verified": False,
                                         "training_complete": True,
                                         "safety_verified": True,
                                         "owner_exit_verified": True,
                                         "aggregate": {"single_seed_only": True}})
    atomic_json(stage / "coordinator_terminal.json", {"pid": 923, "returncode": 0,
                                                      "published": True})
    atomic_json(stage / "owner_exit.json", {"owner_exited": True,
                                            "descendants_exited": True,
                                            "actual_returncode": 0,
                                            "launcher_returncode": 0})
    monkeypatch.setattr(run.time, "time", lambda: run.EPOCH + 5100)
    monkeypatch.setattr(run, "verify_prepared", lambda root: True)
    run.ack_coordinator_exit(tmp_path, observed_session=101,
                             observed_pid=923, observed_returncode=0)
    assert prior._read(output / "summary.json")["coordinator_exit_verified"] is True
    assert prior._read(stage / "budget.json")["elapsed_seconds"] >= 5100


def test_nonzero_coordinator_exit_retracts_published_comparison(tmp_path, monkeypatch):
    stage = tmp_path / "diagnostics" / run.RUN
    output = tmp_path / "results" / run.RUN
    stage.mkdir(parents=True)
    output.mkdir(parents=True)
    atomic_json(stage / "budget.json", {"epoch": run.EPOCH, "deadline": run.DEADLINE,
                                        "limit_seconds": 18000, "elapsed_seconds": 5000,
                                        "complete": True, "session_start_utc": None})
    atomic_json(output / "summary.json", {"complete": True,
                                         "training_complete": True,
                                         "safety_verified": True,
                                         "owner_exit_verified": True,
                                         "coordinator_exit_verified": False,
                                         "aggregate": {"single_seed_only": True}})
    atomic_json(stage / "coordinator_terminal.json", {"pid": 923, "returncode": 0,
                                                      "published": True})
    atomic_json(stage / "owner_exit.json", {"owner_exited": True,
                                            "descendants_exited": True,
                                            "actual_returncode": 0,
                                            "launcher_returncode": 0})
    monkeypatch.setattr(run.time, "time", lambda: run.EPOCH + 5100)
    monkeypatch.setattr(run, "verify_prepared", lambda root: True)
    with pytest.raises(ValueError):
        run.ack_coordinator_exit(tmp_path, observed_session=101,
                                 observed_pid=923, observed_returncode=1)
    summary = prior._read(output / "summary.json")
    assert summary["complete"] is False
    assert "aggregate" not in summary
    assert prior._read(stage / "budget.json")["complete"] is False


@pytest.mark.skipif(os.name != "nt", reason="Windows Job integration")
def test_real_venv_launcher_binds_actual_python_before_ack(tmp_path):
    identity = tmp_path / "actual.json"
    ack = tmp_path / "ack.json"
    token = "0123456789abcdef0123456789abcdef"
    body = (
        "import json,os,pathlib,sys,time;"
        "identity,ack,supervisor,token=sys.argv[1:];"
        "pathlib.Path(identity).write_text(json.dumps({'pid':os.getpid(),"
        "'launcher_pid':os.getppid(),'supervisor_pid':int(supervisor),"
        "'token':token}),encoding='utf-8');"
        "end=time.monotonic()+10;"
        "\nwhile not pathlib.Path(ack).exists() and time.monotonic()<end: time.sleep(.02)"
        "\nassert json.loads(pathlib.Path(ack).read_text(encoding='utf-8'))"
        "=={'pid':os.getpid(),'token':token}"
    )
    command = [sys.executable, "-B", "-c", body, str(identity), str(ack),
               str(os.getpid()), token]
    with (tmp_path / "out.log").open("x", encoding="utf-8") as out, \
            (tmp_path / "err.log").open("x", encoding="utf-8") as err:
        proof = execute_owned(tmp_path, command, out=out, err=err,
                              identity=identity, ack=ack, token=token, timeout=30)
    assert run.validate_owned_exit(proof, expected_pid=proof["owner_pid"]) > 0
