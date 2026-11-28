"""One-shot formal A/B lifecycle, seals and fail-closed publication."""

import importlib
import json
import copy
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from experiments.critic_probe.trajectory import REWARD_SCALE

from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.domain import DatasetSplit


ROOT = Path(__file__).resolve().parents[2]


def _stage():
    return importlib.import_module("experiments.ppo_first_multi_alt_ab_20261021")


def test_formal_gate_accepts_only_actual_completed_screen_with_unchanged_seals():
    stage = _stage()
    report = stage.accept_screen(ROOT)
    assert report["passed"] is True
    assert report["rows"] == 48 and report["branches"] == 240
    assert report["nonzero_mean_rows"] == 45
    assert report["training_started"] is False
    assert len(report["input_sha256"]) == 307


def test_formal_inputs_bind_all_300_train_and_45_validation_pickles():
    stage = _stage()
    config = ExperimentConfig.load(ROOT / "configs/train_day_v2.yaml")
    manifest = json.loads((config.processed_dir / "manifest.json").read_text(encoding="utf-8"))
    paths = stage.formal_input_paths(ROOT, config, manifest)
    names = {str(path.relative_to(ROOT)).replace("\\", "/") for path in paths}
    assert len(paths) == len(names) == 352
    assert len([path for path in paths if path.suffix == ".pkl" and
                path.name.startswith("train-")]) == 300
    assert len([path for path in paths if path.suffix == ".pkl" and
                path.name.startswith("validation-")]) == 45
    assert "configs/train_day_v2.yaml" in names
    assert "configs/base.yaml" in names
    assert "configs/synthetic_day_v2.yaml" in names
    assert "data/synthetic/real_templates_day_v2/audit_after.json" in names


def test_formal_owner_refuses_expired_or_prior_attempt_before_any_output(tmp_path):
    stage = _stage()
    diagnostics = tmp_path / "diagnostics" / stage.RUN
    diagnostics.mkdir(parents=True)
    stage.atomic_json(diagnostics / "budget.json", {
        "epoch": stage.EPOCH, "deadline": stage.DEADLINE,
        "limit_seconds": stage.DEADLINE - stage.EPOCH,
        "no_new_compute": stage.NO_NEW_COMPUTE,
        "elapsed_seconds": 0, "session_start_utc": None,
        "sessions": 0, "owner_pid": None, "complete": False,
        "status": "planned"})
    with pytest.raises(TimeoutError):
        stage.run_owned(tmp_path, clock=lambda: stage.NO_NEW_COMPUTE)
    assert not (tmp_path / "results" / stage.RUN).exists()
    assert not (diagnostics / "owner.claim").exists()
    (tmp_path / "results" / stage.RUN).mkdir(parents=True)
    with pytest.raises(FileExistsError):
        stage.run_owned(tmp_path, clock=lambda: stage.EPOCH + 1)


def test_real_preflight_authenticates_before_train_and_validation_unpickle():
    stage = _stage()
    prepared = stage.prepare_inputs(ROOT, device="cpu")
    assert [day.instance_id for day in prepared["training"]] == [
        f"train-{scale}-{index:03d}" for scale in (60, 80, 100) for index in range(4)]
    assert [day.instance_id for day in prepared["validation"]] == [
        f"validation-{scale}-{index:03d}" for scale in (60, 80, 100) for index in range(2)]
    assert len(prepared["input_hashes"]) == 352
    assert prepared["parent"].training is False
    assert all(not parameter.requires_grad for parameter in prepared["parent"].parameters())
    assert prepared["schema"] is not None


def test_prepare_inputs_stops_before_instance_load_when_authentication_fails(monkeypatch):
    stage = _stage()
    calls = []
    def forbid_load(*args):
        calls.append(True)
        raise AssertionError("untrusted pickle reached instance loader")
    monkeypatch.setattr(stage, "load_day_instances", forbid_load, raising=False)
    monkeypatch.setattr(stage, "authenticate_sealed_parent", lambda *args: (_ for _ in ()).throw(
        ValueError("approval changed")), raising=False)
    with pytest.raises(ValueError, match="approval changed"):
        stage.prepare_inputs(ROOT, device="cpu")
    assert calls == []


def test_owned_failure_closes_original_budget_and_never_retries(tmp_path, monkeypatch):
    stage = _stage()
    diagnostics = tmp_path / "diagnostics" / stage.RUN
    diagnostics.mkdir(parents=True)
    stage.atomic_json(diagnostics / "budget.json", {
        "epoch": stage.EPOCH, "deadline": stage.DEADLINE,
        "limit_seconds": stage.DEADLINE - stage.EPOCH,
        "no_new_compute": stage.NO_NEW_COMPUTE,
        "elapsed_seconds": 0, "session_start_utc": None,
        "sessions": 0, "owner_pid": None, "complete": False,
        "status": "planned"})
    monkeypatch.setattr(stage, "accept_screen", lambda root: {"passed": True})
    monkeypatch.setattr(stage, "_run_formal", lambda root, **kwargs: (_ for _ in ()).throw(
        ValueError("unsafe endpoint")), raising=False)
    with pytest.raises(ValueError, match="unsafe endpoint"):
        stage.run_owned(tmp_path, clock=lambda: stage.EPOCH + 10)
    budget = json.loads((diagnostics / "budget.json").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "results" / stage.RUN / "summary.json").read_text(
        encoding="utf-8"))
    assert budget["sessions"] == 1 and budget["status"] == "failed"
    assert budget["session_start_utc"] is None and budget["owner_pid"] is None
    assert summary["complete"] is False and summary["status"] == "failed_no_comparison"
    assert "aggregate" not in summary
    assert not (diagnostics / "owner.claim").exists()
    with pytest.raises(FileExistsError):
        stage.run_owned(tmp_path, clock=lambda: stage.EPOCH + 20)


def test_pair_commit_requires_two_finite_identical_identity_arms(tmp_path):
    stage = _stage()
    arms = {name: {"model": torch.nn.Linear(2, 2), "counts": [4] * 4 + [0] * 8}
            for name in ("control", "treatment")}
    receipt = stage.publish_pair(tmp_path, arms, block=1,
                                 identity={"input_sha256": "a"},
                                 counts=[4] * 4 + [0] * 8)
    assert set(receipt["arms"]) == {"control", "treatment"}
    assert stage.verify_pair(tmp_path, receipt, {"input_sha256": "a"}) is True
    assert len(list(tmp_path.glob("*/pair-0001.pt"))) == 2
    with torch.no_grad():
        arms["treatment"]["model"].weight.fill_(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        stage.publish_pair(tmp_path, arms, block=2,
                           identity={"input_sha256": "a"},
                           counts=[4] * 8 + [0] * 4)
    assert not (tmp_path / "pair-02.json").exists()


def test_complete_branch_validator_rejects_unsafe_or_missing_alternatives():
    stage = _stage()
    row = {"instance_id": "train-60-000", "scale": 60, "complete": True,
           "original_complete": True, "alternative_complete": [True] * 4,
           "original_actions": [[0, i] for i in range(60)],
           "alternative_full_actions": [[[0, i] for i in range(60)] for _ in range(4)],
           "original_action": [0, 0], "sampled_first_pair": [0, 0],
           "alternative_actions": [[0, 0]] * 4,
           "sampled_alternative_pairs": [[0, 0]] * 4,
           "original_tardiness": 5., "alternative_tardinesses": [6.] * 4,
           "original_makespan": 100., "alternative_makespans": [100.] * 4,
           "filtered_candidates": 0, "raw_advantage": 1. / REWARD_SCALE}
    assert stage.validate_branch(row, "train-60-000") is True
    with pytest.raises(ValueError):
        stage.validate_branch({**row, "alternative_complete": [True] * 3},
                              "train-60-000")
    with pytest.raises(ValueError):
        stage.validate_branch({**row, "alternative_makespans": [721.] * 4},
                              "train-60-000")
    with pytest.raises(ValueError, match="provenance"):
        stage.validate_branch({**row, "sampled_first_pair": [1, 0]}, "train-60-000")


def test_publication_gate_requires_real_exit_matching_nonce_closed_budget_and_tail():
    stage = _stage()
    budget = {"epoch": stage.EPOCH, "deadline": stage.DEADLINE,
              "sessions": 1, "owner_pid": None, "session_start_utc": None,
              "status": "pending_owner_exit", "elapsed_seconds": 4000.}
    summary = {"status": "verified_pending_owner_exit", "complete": False,
               "training_complete": True, "safety_verified": True,
               "formal_data_modified": False, "blocks_completed": 6,
               "test_days_read": False}
    owner = {"session_id": 321, "actual_pid": 1234, "returncode": 0,
             "nonce": "owned"}
    assert stage.publication_gate(summary, budget, owner,
                                  observed_session=321, observed_pid=1234,
                                  observed_returncode=0, expected_nonce="owned",
                                  locks_clear=True, owner_process_alive=False,
                                  now=stage.EPOCH + 4100)
    with pytest.raises(ValueError):
        stage.publication_gate(summary, budget, owner,
                               observed_session=321, observed_pid=999,
                               observed_returncode=0, expected_nonce="owned",
                               locks_clear=True, owner_process_alive=False,
                               now=stage.EPOCH + 4100)
    with pytest.raises(ValueError):
        stage.publication_gate(summary, budget, owner,
                               observed_session=321, observed_pid=1234,
                               observed_returncode=0, expected_nonce="owned",
                               locks_clear=False, owner_process_alive=False,
                               now=stage.EPOCH + 4100)
    with pytest.raises(ValueError, match="exit0"):
        stage.publication_gate(summary, budget, owner,
                               observed_session=321, observed_pid=1234,
                               observed_returncode=0, expected_nonce="owned",
                               locks_clear=True, owner_process_alive=True,
                               now=stage.EPOCH + 4100)
    with pytest.raises(TimeoutError):
        stage.publication_gate(summary, budget, owner,
                               observed_session=321, observed_pid=1234,
                               observed_returncode=0, expected_nonce="owned",
                               locks_clear=True, owner_process_alive=False,
                               now=stage.DEADLINE - 100)


def test_windows_owner_liveness_predicate_requires_actual_process_exit():
    stage = _stage()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        assert stage.process_alive(child.pid) is True
    finally:
        child.terminate()
        assert child.wait(timeout=10) is not None
    assert stage.process_alive(child.pid) is False


def test_worker_cli_exposes_only_single_formal_entrypoint():
    stage = _stage()
    with pytest.raises(SystemExit) as stopped:
        stage.main(["--help"])
    assert stopped.value.code == 0


def test_negative_screen_is_explicitly_not_a_positive_gain_claim():
    stage = _stage()
    ids_train = [f"train-{scale}-{index:03d}" for scale in (60, 80, 100)
                 for index in range(4)]
    ids_val = [f"validation-{scale}-{index:03d}" for scale in (60, 80, 100)
               for index in range(2)]
    def endpoint(ids, tardiness):
        return {"days": [{"instance_id": name, "total_tardiness": tardiness,
                          "complete": True, "makespan": 100,
                          "blocked_candidate_count": 0,
                          "actions": [[0, i] for i in range(int(name.split("-")[1]))]}
                         for name in ids],
                "total_tardiness": len(ids) * tardiness}
    endpoints = {"initial": {"train": endpoint(ids_train, 10.),
                              "validation": endpoint(ids_val, 10.)},
                 "arms": {name: {"train": endpoint(ids_train, 11.),
                                  "validation": endpoint(ids_val, 11.)}
                          for name in ("control", "treatment")}}
    aggregate = stage.assess_endpoints(endpoints)
    assert aggregate["predeclared_screen_passed"] is False
    assert aggregate["single_seed_only"] is True
    assert aggregate["pure_model_test_claim"] is False


@pytest.mark.parametrize("tamper", [None, "source", "input", "checkpoint", "owner",
                                    "anchor", "tail", "claim_unlink"])
def test_one_owner_fake_six_block_worker_remains_pending_until_actual_exit(tmp_path,
                                                                           monkeypatch,
                                                                           tamper):
    stage = _stage()
    core = importlib.import_module("experiments.ppo_first_multi_alt_ab_core_20261021")
    diagnostics = tmp_path / "diagnostics" / stage.RUN
    diagnostics.mkdir(parents=True)
    stage.atomic_json(diagnostics / "budget.json", {
        "epoch": stage.EPOCH, "deadline": stage.DEADLINE,
        "limit_seconds": stage.DEADLINE - stage.EPOCH,
        "no_new_compute": stage.NO_NEW_COMPUTE,
        "elapsed_seconds": 0, "session_start_utc": None,
        "sessions": 0, "owner_pid": None, "complete": False,
        "status": "planned"})
    source = tmp_path / "frozen-source.py"
    source.write_text("frozen", encoding="utf-8")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    input_paths = [data_dir / f"frozen-{index:03d}.pkl" for index in range(352)]
    for path in input_paths:
        path.write_bytes(b"frozen")
    (data_dir / "manifest.json").write_text("{}", encoding="utf-8")
    parent = torch.nn.ParameterList([torch.nn.Parameter(torch.ones(1))
                                     for _ in range(66)])
    parent.eval()
    training = [SimpleNamespace(instance_id=f"train-{scale}-{index:03d}",
                                n_tasks=scale, split=DatasetSplit.TRAIN)
                for scale in (60, 80, 100) for index in range(4)]
    validation = [SimpleNamespace(instance_id=f"validation-{scale}-{index:03d}",
                                  n_tasks=scale, split=DatasetSplit.VALIDATION)
                  for scale in (60, 80, 100) for index in range(2)]
    monkeypatch.setattr(stage, "accept_screen", lambda root: {"passed": True})
    monkeypatch.setattr(stage, "process_alive", lambda pid: False)
    monkeypatch.setattr(stage, "_source_paths", lambda root: (source,))
    monkeypatch.setattr(stage.ExperimentConfig, "load", lambda path:
                        SimpleNamespace(processed_dir=data_dir))
    monkeypatch.setattr(stage, "formal_input_paths", lambda root, config, manifest:
                        tuple(input_paths))
    monkeypatch.setattr(stage, "prepare_inputs", lambda root, device: {
        "parent": parent, "schema": None, "training": training,
        "validation": validation,
        "input_hashes": {str(path): stage.sha(path) for path in input_paths}})
    monkeypatch.setattr(stage.torch.cuda, "is_available", lambda: True)
    def fake_arms(model, schema, stop):
        return {name: {"model": copy.deepcopy(model), "counts": [0] * 12}
                for name in core.NAMES}
    monkeypatch.setattr(core, "make_arms", fake_arms)
    def branch(day):
        actions = [[0, i] for i in range(day.n_tasks)]
        return {"instance_id": day.instance_id, "scale": day.n_tasks,
                "complete": True, "original_complete": True,
                "alternative_complete": [True] * 4,
                "original_actions": actions, "alternative_full_actions": [actions] * 4,
                "original_action": [0, 0], "sampled_first_pair": [0, 0],
                "alternative_actions": [[0, 0]] * 4,
                "sampled_alternative_pairs": [[0, 0]] * 4,
                "original_tardiness": 1., "alternative_tardinesses": [2.] * 4,
                "original_makespan": 100., "alternative_makespans": [100.] * 4,
                "filtered_candidates": 0, "raw_advantage": 1. / REWARD_SCALE}
    def fake_block(arms, bank, schema, indices, **kwargs):
        result = {}
        for name in core.NAMES:
            for index in indices:
                arms[name]["counts"][index] += 1
            result[name] = {"rows": [branch(bank[index]) for index in indices],
                            "counts": list(arms[name]["counts"]),
                            "transitions": sum(bank[index].n_tasks for index in indices),
                            "compute_seconds": 1.,
                            "optimization": {"optimized_transitions": 1.,
                                             "full_buffer_diagnostics_complete": 1.}}
        return result
    monkeypatch.setattr(core, "train_block", fake_block)
    def endpoint(days):
        return {"days": [{"instance_id": day.instance_id, "complete": True,
                          "blocked_candidate_count": 0, "makespan": 100.,
                          "total_tardiness": 1.,
                          "actions": [[0, i] for i in range(day.n_tasks)]}
                         for day in days], "total_tardiness": float(len(days))}
    monkeypatch.setattr(core, "evaluate_endpoints", lambda parent, arms, train, val,
                        schema, stop: {"initial": {"train": endpoint(train),
                                                  "validation": endpoint(val)},
                                       "arms": {name: {"train": endpoint(train),
                                                       "validation": endpoint(val)}
                                                for name in core.NAMES}})
    assert stage.run_owned(tmp_path, clock=lambda: stage.EPOCH + 100) == 0
    summary = json.loads((tmp_path / "results" / stage.RUN / "summary.json").read_text())
    budget = json.loads((diagnostics / "budget.json").read_text())
    assert summary["status"] == "verified_pending_owner_exit"
    assert summary["complete"] is False and summary["blocks_completed"] == 6
    assert summary["training_complete"] is True and summary["safety_verified"] is True
    assert "aggregate" not in summary
    assert budget["status"] == "pending_owner_exit" and budget["sessions"] == 1
    assert budget["owner_pid"] is None and budget["session_start_utc"] is None
    assert not (diagnostics / "owner.claim").exists()
    assert len(list((tmp_path / "checkpoints" / stage.RUN).glob("pair-??.json"))) == 6
    nonce = json.loads((diagnostics / "owner_identity.json").read_text())["nonce"]
    stage.atomic_json(diagnostics / "owner_exit.json", {
        "session_id": 123, "actual_pid": os.getpid(), "returncode": 0,
        "nonce": nonce})
    if tamper == "source":
        source.write_text("changed", encoding="utf-8")
    elif tamper == "input":
        input_paths[0].write_bytes(b"changed")
    elif tamper == "checkpoint":
        pointer = tmp_path / "checkpoints" / stage.RUN / "control" / "pair-0006.pt"
        pointer.write_bytes(b"changed")
    elif tamper == "owner":
        stage.atomic_json(diagnostics / "owner_exit.json", {
            "session_id": 123, "actual_pid": os.getpid() + 1,
            "returncode": 0, "nonce": nonce})
    expected_source_sha = stage.sha(diagnostics / "source_gate.json")
    if tamper == "anchor":
        expected_source_sha = "0" * 64
    if tamper == "claim_unlink":
        original_unlink = Path.unlink
        def refuse_finalize_claim(path, *args, **kwargs):
            if path.name == "finalize.claim":
                raise OSError("injected finalizer-claim cleanup failure")
            return original_unlink(path, *args, **kwargs)
        monkeypatch.setattr(Path, "unlink", refuse_finalize_claim)
    ticks = iter((stage.EPOCH + 200, stage.EPOCH + 201,
                  stage.EPOCH + 2000 if tamper == "tail" else stage.EPOCH + 202,
                  stage.EPOCH + 2001 if tamper == "tail" else stage.EPOCH + 203))
    clock = lambda: next(ticks, stage.EPOCH + 2002 if tamper == "tail"
                         else stage.EPOCH + 204)
    if tamper is None:
        result = stage.finalize(tmp_path, observed_session=123,
                                observed_pid=os.getpid(), observed_returncode=0,
                                expected_source_gate_sha256=expected_source_sha,
                                clock=clock)
        assert result["complete"] is True
        assert result["predeclared_screen_passed"] is False
        published = json.loads((tmp_path / "results" / stage.RUN / "summary.json").read_text())
        assert published["complete"] is True
        assert published["aggregate"]["pure_model_test_claim"] is False
        assert published["aggregate"]["compute_seconds_by_arm"] == {
            "control": 6., "treatment": 6.}
        assert json.loads((diagnostics / "budget.json").read_text())["complete"] is True
    else:
        with pytest.raises((ValueError, RuntimeError, FileNotFoundError,
                            TimeoutError, OSError)):
            stage.finalize(tmp_path, observed_session=123,
                           observed_pid=os.getpid(), observed_returncode=0,
                           expected_source_gate_sha256=expected_source_sha,
                           clock=clock)
        rejected = json.loads((tmp_path / "results" / stage.RUN / "summary.json").read_text())
        assert rejected["complete"] is False and "aggregate" not in rejected
        assert not (tmp_path / "results" / stage.RUN / "aggregate.json").exists()
