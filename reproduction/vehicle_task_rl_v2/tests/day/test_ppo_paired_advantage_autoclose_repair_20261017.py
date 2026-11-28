"""A new closure gate must not inherit the frozen October 15 ACK race."""

import hashlib
import importlib

import pytest

from experiments.critic_probe.runner import atomic_json


RUN = "ppo_paired_advantage_autoclose_repair_20261017"
EPOCH = 1000.0
DEADLINE = 3000.0


def _repair():
    try:
        return importlib.import_module(
            "experiments.ppo_paired_advantage_autoclose_repair_20261017"
        )
    except ModuleNotFoundError as error:
        pytest.fail(f"Independent closure gate not implemented: {error}")


def _sealed_pending(root):
    stage = root / "diagnostics" / RUN
    output = root / "results" / RUN
    stage.mkdir(parents=True)
    output.mkdir(parents=True)
    source = root / "sealed_source.py"
    source.write_bytes(b"frozen input\n")
    digest = hashlib.sha256(b"frozen input\n").hexdigest()
    atomic_json(stage / "source_gate.json", {str(source): digest})
    manifest_sha = hashlib.sha256((stage / "source_gate.json").read_bytes()).hexdigest()
    atomic_json(stage / "budget.json", {
        "epoch": EPOCH, "deadline": DEADLINE, "limit_seconds": 2000,
        "elapsed_seconds": 100, "complete": True,
        "session_start_utc": None, "status": "complete",
    })
    atomic_json(stage / "coordinator_terminal.json", {
        "pid": 923, "returncode": 0, "published": True,
        "worker_proof": {"owner_pid": 42},
    })
    atomic_json(stage / "worker_identity.json", {"actual_pid": 42})
    atomic_json(stage / "owner_exit.json", {
        "owner_pid": 42,
        "owner_exited": True, "descendants_exited": True,
        "actual_returncode": 0, "launcher_returncode": 0,
        "descendant_cleanup_required": False, "timed_out": False,
    })
    atomic_json(output / "summary.json", {
        "status": "complete", "complete": True,
        "training_complete": True, "safety_verified": True,
        "owner_exit_verified": True, "coordinator_exit_verified": False,
        "aggregate": {"single_seed_only": True},
    })
    return stage, output, source, manifest_sha


def _proof(manifest_sha):
    return {
        "observed_worker_pid": 42,
        "expected_source_gate_sha256": manifest_sha,
        "expected_epoch": EPOCH,
        "expected_deadline": DEADLINE,
    }


def _read(path):
    import json

    return json.loads(path.read_text(encoding="utf-8"))


class AdvancingClock:
    def __init__(self, value, step):
        self.value = value
        self.step = step

    def __call__(self):
        current = self.value
        self.value += self.step
        return current


class InterruptAfterPublication:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.calls == 3:
            raise KeyboardInterrupt("root audit interrupted")
        return EPOCH + 200 + self.calls * .01


def test_advancing_clock_ack_publishes_only_after_real_exit(tmp_path):
    stage, output, _, manifest_sha = _sealed_pending(tmp_path)
    repair = _repair()

    assert repair.ack_coordinator_exit(
        tmp_path, observed_session=101, observed_pid=923,
        observed_returncode=0, reserve_seconds=600,
        clock=AdvancingClock(EPOCH + 200, .01),
        **_proof(manifest_sha),
    ) is True

    summary = _read(output / "summary.json")
    budget = _read(stage / "budget.json")
    assert summary["complete"] is True
    assert summary["coordinator_exit_verified"] is True
    assert summary["coordinator_observed_session"] == 101
    assert summary["aggregate"] == {"single_seed_only": True}
    assert 800 <= budget["elapsed_seconds"] < budget["limit_seconds"]


def test_overrun_retracts_aggregate_and_every_completion_bit(tmp_path, monkeypatch):
    stage, output, _, manifest_sha = _sealed_pending(tmp_path)
    repair = _repair()
    published_ack = []
    original_atomic_json = repair.atomic_json

    def capture_ack(path, data):
        if path == output / "summary.json" and data.get("coordinator_exit_verified") is True:
            published_ack.append(True)
        return original_atomic_json(path, data)

    monkeypatch.setattr(repair, "atomic_json", capture_ack)

    with pytest.raises(TimeoutError):
        repair.ack_coordinator_exit(
            tmp_path, observed_session=101, observed_pid=923,
            observed_returncode=0, reserve_seconds=600,
            clock=AdvancingClock(EPOCH + 200, 350),
            **_proof(manifest_sha),
        )

    summary = _read(output / "summary.json")
    budget = _read(stage / "budget.json")
    assert published_ack == [True]
    assert summary["status"] == "failed_no_comparison"
    assert summary["complete"] is False
    assert summary["training_complete"] is False
    assert summary["safety_verified"] is False
    assert summary["owner_exit_verified"] is False
    assert summary["coordinator_exit_verified"] is False
    assert "aggregate" not in summary
    assert budget["status"] == "failed"
    assert budget["complete"] is False
    assert budget["session_start_utc"] is None


def test_nonzero_observed_exit_and_source_drift_cannot_publish(tmp_path):
    repair = _repair()
    _, output, _, manifest_sha = _sealed_pending(tmp_path)
    with pytest.raises(ValueError):
        repair.ack_coordinator_exit(
            tmp_path, observed_session=101, observed_pid=923,
            observed_returncode=1, reserve_seconds=600,
            clock=AdvancingClock(EPOCH + 200, .01),
            **_proof(manifest_sha),
        )
    assert "aggregate" not in _read(output / "summary.json")

    other = tmp_path / "other"
    stage, other_output, source, manifest_sha = _sealed_pending(other)
    source.write_bytes(b"mutated input\n")
    atomic_json(stage / "source_gate.json", {
        str(source): hashlib.sha256(b"mutated input\n").hexdigest(),
    })
    with pytest.raises(ValueError):
        repair.ack_coordinator_exit(
            other, observed_session=101, observed_pid=923,
            observed_returncode=0, reserve_seconds=600,
            clock=AdvancingClock(EPOCH + 200, .01),
            **_proof(manifest_sha),
        )
    assert "aggregate" not in _read(other_output / "summary.json")


def test_short_tail_reserve_fails_closed_before_ack(tmp_path):
    _, output, _, manifest_sha = _sealed_pending(tmp_path)
    repair = _repair()

    with pytest.raises(ValueError):
        repair.ack_coordinator_exit(
            tmp_path, observed_session=101, observed_pid=923,
            observed_returncode=0, reserve_seconds=5,
            clock=AdvancingClock(EPOCH + 200, .01),
            **_proof(manifest_sha),
        )

    summary = _read(output / "summary.json")
    assert summary["complete"] is False
    assert "aggregate" not in summary


@pytest.mark.parametrize("bad_elapsed", [float("nan"), "not-a-number"])
def test_invalid_elapsed_retracts_both_summary_and_budget(tmp_path, bad_elapsed):
    stage, output, _, manifest_sha = _sealed_pending(tmp_path)
    budget = _read(stage / "budget.json")
    budget["elapsed_seconds"] = bad_elapsed
    if isinstance(bad_elapsed, float):
        import json
        (stage / "budget.json").write_text(json.dumps(budget), encoding="utf-8")
    else:
        atomic_json(stage / "budget.json", budget)

    with pytest.raises(ValueError):
        _repair().ack_coordinator_exit(
            tmp_path, observed_session=101, observed_pid=923,
            observed_returncode=0, reserve_seconds=600,
            clock=AdvancingClock(EPOCH + 200, .01),
            **_proof(manifest_sha),
        )

    assert "aggregate" not in _read(output / "summary.json")
    budget = _read(stage / "budget.json")
    assert budget["status"] == "failed"
    assert budget["complete"] is False
    assert budget["session_start_utc"] is None
    assert budget["elapsed_seconds"] >= 200


def test_other_workers_clean_exit_cannot_ack_this_worker(tmp_path):
    stage, output, _, manifest_sha = _sealed_pending(tmp_path)
    owner = _read(stage / "owner_exit.json")
    owner["owner_pid"] = 99
    atomic_json(stage / "owner_exit.json", owner)
    budget = _read(stage / "budget.json")
    budget["session_start_utc"] = EPOCH + 100
    budget["owner_pid"] = 42
    atomic_json(stage / "budget.json", budget)

    with pytest.raises(ValueError):
        _repair().ack_coordinator_exit(
            tmp_path, observed_session=101, observed_pid=923,
            observed_returncode=0, reserve_seconds=600,
            clock=AdvancingClock(EPOCH + 200, .01),
            **_proof(manifest_sha),
        )
    assert "aggregate" not in _read(output / "summary.json")
    budget = _read(stage / "budget.json")
    assert budget["status"] == "failed"
    assert budget["session_start_utc"] == EPOCH + 100
    assert budget["owner_pid"] == 42


def test_self_declared_budget_extension_cannot_ack(tmp_path):
    stage, output, _, manifest_sha = _sealed_pending(tmp_path)
    budget = _read(stage / "budget.json")
    budget["deadline"] += 1000
    budget["limit_seconds"] += 1000
    atomic_json(stage / "budget.json", budget)

    with pytest.raises(ValueError):
        _repair().ack_coordinator_exit(
            tmp_path, observed_session=101, observed_pid=923,
            observed_returncode=0, reserve_seconds=600,
            clock=AdvancingClock(EPOCH + 200, .01),
            **_proof(manifest_sha),
        )
    assert "aggregate" not in _read(output / "summary.json")


@pytest.mark.parametrize("malformed_proof", [None, []])
def test_malformed_worker_proof_fails_without_false_budget_closure(
        tmp_path, malformed_proof):
    stage, output, _, manifest_sha = _sealed_pending(tmp_path)
    terminal = _read(stage / "coordinator_terminal.json")
    terminal["worker_proof"] = malformed_proof
    atomic_json(stage / "coordinator_terminal.json", terminal)
    budget = _read(stage / "budget.json")
    budget["session_start_utc"] = EPOCH + 100
    budget["owner_pid"] = 42
    atomic_json(stage / "budget.json", budget)

    with pytest.raises(ValueError):
        _repair().ack_coordinator_exit(
            tmp_path, observed_session=101, observed_pid=923,
            observed_returncode=0, reserve_seconds=600,
            clock=AdvancingClock(EPOCH + 200, .01),
            **_proof(manifest_sha),
        )
    summary = _read(output / "summary.json")
    budget = _read(stage / "budget.json")
    assert summary["complete"] is False
    assert "aggregate" not in summary
    assert budget["complete"] is False
    assert budget["status"] == "failed"
    assert budget["session_start_utc"] == EPOCH + 100
    assert budget["owner_pid"] == 42


def test_interrupt_after_ack_publication_retracts_it(tmp_path):
    stage, output, _, manifest_sha = _sealed_pending(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        _repair().ack_coordinator_exit(
            tmp_path, observed_session=101, observed_pid=923,
            observed_returncode=0, reserve_seconds=600,
            clock=InterruptAfterPublication(),
            **_proof(manifest_sha),
        )
    summary = _read(output / "summary.json")
    budget = _read(stage / "budget.json")
    assert summary["coordinator_exit_verified"] is False
    assert summary["complete"] is False
    assert "aggregate" not in summary
    assert budget["status"] == "failed"
