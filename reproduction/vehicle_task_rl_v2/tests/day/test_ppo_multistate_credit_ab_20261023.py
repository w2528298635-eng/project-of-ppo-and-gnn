"""New run's output may publish only a sealed, actual-exit complete pair."""

import copy
import importlib
import json
import os

import pytest

from tests.day.test_ppo_signal_kernel import day, fixture
from vehicle_task_rl.models.actor_critic import HeteroActorCritic


def stage():
    return importlib.import_module("experiments.ppo_multistate_credit_ab_20261023")


def _endpoints(spread_train=99., spread_validation=97., one_day=False):
    ids = {"train": [f"train-{scale}-{index:03d}"
                      for scale in (60, 80, 100) for index in range(4)],
           "validation": [f"validation-{scale}-{index:03d}"
                          for scale in (60, 80, 100) for index in range(15)]}
    def endpoint(split, cost, sparse=False):
        rows = []
        for index, name in enumerate(ids[split]):
            n = int(name.split("-")[1])
            value = cost if not sparse or index == 0 else 100.
            rows.append({"instance_id": name, "complete": True,
                         "blocked_candidate_count": 0, "makespan": 700.,
                         "total_tardiness": value,
                         "actions": [[0, task] for task in range(n)]})
        return {"days": rows, "total_tardiness": sum(row["total_tardiness"] for row in rows)}
    return {"initial": {split: endpoint(split, 100.) for split in ids},
            "arms": {"first4": {split: endpoint(split, 100.) for split in ids},
                     "spread4": {"train": endpoint("train", spread_train),
                                 "validation": endpoint("validation", spread_validation,
                                                        one_day)}}}


def test_screen_requires_train_validation_and_nonconcentrated_gain():
    result = stage().assess_endpoints(_endpoints())
    assert result["predeclared_screen_passed"] is True
    assert result["single_seed_only"] is True
    assert result["test_evaluation"] is False
    assert result["spread4_vs_first4"]["train"]["delta_minutes"] < 0
    assert result["spread4_vs_first4"]["validation"]["delta_minutes"] < 0
    concentrated = stage().assess_endpoints(_endpoints(spread_validation=0., one_day=True))
    assert concentrated["predeclared_screen_passed"] is False
    assert concentrated["screening"]["spread4"]["gain_excluding_best_day_minutes"] == 0
    with pytest.raises(ValueError):
        bad = _endpoints()
        bad["arms"]["spread4"]["validation"]["days"][0]["makespan"] = 721.
        stage().assess_endpoints(bad)


def test_branch_validation_rejects_missing_and_unsafe_continuations():
    model, schema, _ = fixture(n=4)
    row = stage().signal.rollout(model, day("train-4-000", n=4), schema,
                                 mode="spread4", seed=12)
    assert stage().validate_branch(row, "train-4-000") is True
    bad = copy.deepcopy(row)
    bad["branches"][0]["makespan"] = 721.
    with pytest.raises(ValueError):
        stage().validate_branch(bad, "train-4-000")
    bad = copy.deepcopy(row)
    bad["branches"].pop()
    with pytest.raises(ValueError):
        stage().validate_branch(bad, "train-4-000")


def test_publication_requires_matching_actual_owner_exit_and_closed_budget():
    summary = {"status": "verified_pending_owner_exit", "complete": False,
               "training_complete": True, "safety_verified": True,
               "formal_data_modified": False, "blocks_completed": 6,
               "test_days_read": False}
    budget = {"epoch": 1792691880, "deadline": 1792735080,
              "status": "pending_owner_exit", "sessions": 1,
              "owner_pid": None, "session_start_utc": None,
              "elapsed_seconds": 100.}
    exit_row = {"session_id": 17, "actual_pid": 12345,
                "returncode": 0, "nonce": "token"}
    assert stage().publication_gate(summary, budget, exit_row,
                                    observed_session=17, observed_pid=12345,
                                    observed_returncode=0, expected_nonce="token",
                                    locks_clear=True, owner_process_alive=False,
                                    now=1792692000.) is True
    with pytest.raises(ValueError):
        stage().publication_gate(summary, budget, exit_row,
                                 observed_session=17, observed_pid=12345,
                                 observed_returncode=0, expected_nonce="token",
                                 locks_clear=True, owner_process_alive=True,
                                 now=1792692000.)
    with pytest.raises(ValueError):
        stage().publication_gate(summary, budget, exit_row,
                                 observed_session=18, observed_pid=12345,
                                 observed_returncode=0, expected_nonce="token",
                                 locks_clear=True, owner_process_alive=False,
                                 now=1792692000.)
    with pytest.raises(TimeoutError):
        stage().publication_gate(summary, budget, exit_row,
                                 observed_session=17, observed_pid=12345,
                                 observed_returncode=0, expected_nonce="token",
                                 locks_clear=True, owner_process_alive=False,
                                 now=1792735000.)


def test_owner_refuses_second_attempt_before_parent_or_data_read(tmp_path):
    folder = tmp_path / "diagnostics" / "ppo_multistate_credit_ab_20261023"
    folder.mkdir(parents=True)
    (folder / "budget.json").write_text(json.dumps({"epoch": 1792691880,
        "deadline": 1792735080, "limit_seconds": 43200,
        "no_new_compute": 1792731480, "status": "planned", "sessions": 0,
        "owner_pid": None, "session_start_utc": None}), encoding="utf-8")
    (tmp_path / "results" / "ppo_multistate_credit_ab_20261023").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        stage().run_owned(tmp_path, clock=lambda: 1792692000.)
    assert not (folder / "owner.claim").exists()


def test_owner_refuses_expired_original_window_before_claim(tmp_path):
    folder = tmp_path / "diagnostics" / "ppo_multistate_credit_ab_20261023"
    folder.mkdir(parents=True)
    (folder / "budget.json").write_text(json.dumps({"epoch": 1792691880,
        "deadline": 1792735080, "limit_seconds": 43200,
        "no_new_compute": 1792731480, "status": "planned", "sessions": 0,
        "owner_pid": None, "session_start_utc": None}), encoding="utf-8")
    with pytest.raises(TimeoutError):
        stage().run_owned(tmp_path, clock=lambda: 1792731000.)
    assert not (folder / "owner.claim").exists()


def test_atomic_pair_has_two_finite_66_tensor_models_and_hash_bound_pointer(tmp_path):
    _, schema, graph = fixture(n=4)
    parent = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1],
                              8, 2, graph.candidate_attr.shape[1])
    assert len(parent.state_dict()) == 66
    arms = stage().core.make_arms(parent, schema)
    for arm in arms.values():
        arm["counts"] = [1] * 12
    identity = {"protocol_sha256": "a" * 64,
                "parent_sha256": "b" * 64,
                "source_gate_sha256": "c" * 64,
                "input_gate_sha256": "d" * 64}
    receipt = stage().publish_pair(tmp_path, arms, block=1,
                                   identity=identity, counts=[1] * 12)
    assert set(receipt["arms"]) == {"first4", "spread4"}
    assert stage().verify_pair(tmp_path, receipt, identity) is True
    with pytest.raises(FileExistsError):
        stage().publish_pair(tmp_path, arms, block=1,
                             identity=identity, counts=[1] * 12)
    pointer = tmp_path / "spread4" / "pair-0001.pt"
    pointer.write_bytes(b"changed")
    with pytest.raises(ValueError):
        stage().verify_pair(tmp_path, receipt, identity)


def test_single_owner_closes_pending_budget_without_publishing_aggregate(tmp_path, monkeypatch):
    module = stage()
    folder = tmp_path / "diagnostics" / module.RUN
    folder.mkdir(parents=True)
    (folder / "budget.json").write_text(json.dumps({"epoch": module.EPOCH,
        "deadline": module.DEADLINE, "limit_seconds": 43200,
        "no_new_compute": module.NO_NEW_COMPUTE, "status": "planned", "sessions": 0,
        "owner_pid": None, "session_start_utc": None,
        "elapsed_seconds": 0, "complete": False}), encoding="utf-8")
    monkeypatch.setattr(module.prior_stage, "accept_screen", lambda root: {"passed": True})
    def fake_formal(root, *, nonce, clock):
        path = root / "results" / module.RUN / "summary.json"
        row = json.loads(path.read_text(encoding="utf-8"))
        row.update(status="verified_pending_owner_exit", complete=False,
                   training_complete=True, safety_verified=True, blocks_completed=6)
        path.write_text(json.dumps(row), encoding="utf-8")
    monkeypatch.setattr(module, "_run_formal", fake_formal, raising=False)
    assert module.run_owned(tmp_path, clock=lambda: module.EPOCH + 100.) == 0
    budget = json.loads((folder / "budget.json").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "results" / module.RUN / "summary.json")
                         .read_text(encoding="utf-8"))
    assert budget["sessions"] == 1 and budget["owner_pid"] is None
    assert budget["session_start_utc"] is None and budget["complete"] is False
    assert budget["status"] == "pending_owner_exit"
    assert summary["complete"] is False and "aggregate" not in summary
    assert json.loads((folder / "owner_identity.json").read_text(encoding="utf-8"))[
        "actual_pid"] == os.getpid()
    assert not (folder / "owner.claim").exists()
    with pytest.raises(FileExistsError):
        module.run_owned(tmp_path, clock=lambda: module.EPOCH + 200.)


def test_formal_worker_rejects_foreign_owner_before_cuda_or_input_read(tmp_path):
    module = stage()
    folder = tmp_path / "diagnostics" / module.RUN
    folder.mkdir(parents=True)
    (folder / "owner_identity.json").write_text(
        json.dumps({"actual_pid": 999999, "nonce": "foreign"}), encoding="utf-8")
    (folder / "owner.claim").write_text(
        json.dumps({"actual_pid": 999999, "nonce": "foreign"}), encoding="utf-8")
    (tmp_path / "results" / module.RUN).mkdir(parents=True)
    with pytest.raises(ValueError):
        module._run_formal(tmp_path, nonce="foreign", clock=lambda: module.EPOCH + 100.)
    assert not (tmp_path / "checkpoints" / module.RUN).exists()


def _pending_for_finalizer(root, module):
    stage_dir = root / "diagnostics" / module.RUN
    output = root / "results" / module.RUN
    stage_dir.mkdir(parents=True)
    output.mkdir(parents=True)
    (stage_dir / "budget.json").write_text(json.dumps({
        "epoch": module.EPOCH, "deadline": module.DEADLINE,
        "limit_seconds": 43200, "no_new_compute": module.NO_NEW_COMPUTE,
        "status": "pending_owner_exit", "sessions": 1,
        "owner_pid": None, "session_start_utc": None,
        "elapsed_seconds": 100., "complete": False}), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps({
        "run": module.RUN, "status": "verified_pending_owner_exit",
        "complete": False, "training_complete": True, "safety_verified": True,
        "formal_data_modified": False, "blocks_completed": 6,
        "test_days_read": False}), encoding="utf-8")
    return stage_dir, output


def test_finalizer_missing_actual_exit_fails_closed_without_comparison(tmp_path):
    module = stage()
    stage_dir, output = _pending_for_finalizer(tmp_path, module)
    with pytest.raises((FileNotFoundError, ValueError)):
        module.finalize(tmp_path, observed_session=17, observed_pid=12345,
                        observed_returncode=0,
                        expected_source_gate_sha256="a" * 64,
                        clock=lambda: module.EPOCH + 200.)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    budget = json.loads((stage_dir / "budget.json").read_text(encoding="utf-8"))
    assert summary["complete"] is False and "aggregate" not in summary
    assert budget["complete"] is False and budget["session_start_utc"] is None
    assert not (output / "aggregate.json").exists()
    assert not (stage_dir / "finalize.claim").exists()


def test_finalizer_persists_safe_negative_screen_without_positive_claim(tmp_path, monkeypatch):
    module = stage()
    stage_dir, output = _pending_for_finalizer(tmp_path, module)
    def verified(*args, **kwargs):
        return {"endpoints": _endpoints(spread_train=101.,
                                         spread_validation=101.),
                "compute_seconds_by_arm": {"first4": 10., "spread4": 11.}}
    monkeypatch.setattr(module, "_verify_evidence", verified, raising=False)
    result = module.finalize(tmp_path, observed_session=17, observed_pid=12345,
                             observed_returncode=0,
                             expected_source_gate_sha256="a" * 64,
                             clock=lambda: module.EPOCH + 200.)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    budget = json.loads((stage_dir / "budget.json").read_text(encoding="utf-8"))
    assert result["complete"] is True and result["predeclared_screen_passed"] is False
    assert summary["complete"] is True and summary["owner_exit_verified"] is True
    assert summary["aggregate"]["predeclared_screen_passed"] is False
    assert budget["status"] == "complete" and budget["complete"] is True
    assert budget["elapsed_seconds"] >= 800
    assert not (stage_dir / "finalize.claim").exists()


def test_finalizer_commits_authoritative_summary_only_after_budget_and_claim(
        tmp_path, monkeypatch):
    module = stage()
    stage_dir, output = _pending_for_finalizer(tmp_path, module)
    monkeypatch.setattr(module, "_verify_evidence", lambda *a, **k: {
        "endpoints": _endpoints(),
        "compute_seconds_by_arm": {"first4": 10., "spread4": 11.}})
    original_atomic = module.atomic_json

    def observe_atomic(path, payload):
        if path == output / "summary.json" and payload.get("complete") is True:
            budget = json.loads((stage_dir / "budget.json").read_text(encoding="utf-8"))
            assert budget["complete"] is True and budget["status"] == "complete"
            assert not (stage_dir / "finalize.claim").exists()
            assert (stage_dir / "finalize.attempt.json").exists()
            assert not (output / "aggregate.json").exists()
        return original_atomic(path, payload)

    monkeypatch.setattr(module, "atomic_json", observe_atomic)
    module.finalize(tmp_path, observed_session=17, observed_pid=12345,
                    observed_returncode=0, expected_source_gate_sha256="a" * 64,
                    clock=lambda: module.EPOCH + 200.)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["complete"] is True
    assert summary["aggregate"]["predeclared_screen_passed"] is True
    assert (stage_dir / "finalize.attempt.json").exists()
    with pytest.raises(FileExistsError):
        module.finalize(tmp_path, observed_session=17, observed_pid=12345,
                        observed_returncode=0,
                        expected_source_gate_sha256="a" * 64,
                        clock=lambda: module.EPOCH + 300.)
