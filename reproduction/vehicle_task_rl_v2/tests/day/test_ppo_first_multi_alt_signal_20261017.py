"""Behavioral tests for the new four-alternative first-decision signal."""

import copy
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.day.test_ppo_signal_kernel import day, fixture
from vehicle_task_rl.algorithms.ppo import RolloutBuffer


def _signal():
    return importlib.import_module("experiments.ppo_first_multi_alt_signal_20261017")


def test_only_current_offline_screen_identity_is_eligible():
    signal = _signal()
    assert signal.SCREEN_RUN == "ppo_first_multi_alt_offline_screen_20261021"
    assert (signal.SCREEN_EPOCH, signal.SCREEN_DEADLINE,
            signal.SCREEN_NO_NEW_COMPUTE) == (1792517180, 1792531580, 1792530380)


def _rows():
    rows = []
    for scale in (60, 80, 100):
        for index in range(4):
            for replicate in range(4):
                rows.append({
                    "instance_id": f"train-{scale}-{index:03d}",
                    "scale": scale, "replicate": replicate,
                    "seed": 17101701 * 100 + 4 * ((60, 80, 100).index(scale) * 4 + index)
                            + replicate,
                    "complete": True, "original_complete": True,
                    "alternative_complete": [True] * 4,
                    "original_tardiness": 10.,
                    "alternative_tardinesses": [10.] * 4,
                    "original_makespan": 700.,
                    "alternative_makespans": [700.] * 4,
                    "filtered_candidates": 0,
                    "raw_advantage": 0.,
                    "original_action": [0, 0],
                    "alternative_full_actions": [[[0, task] for task in range(scale)]
                                                 for _ in range(4)],
                    "alternative_actions": [[0, 0]] * 4,
                    "original_actions": [[0, task] for task in range(scale)],
                    "sampled_first_pair": [0, 0],
                    "sampled_alternative_pairs": [[0, 0]] * 4,
                })
    return rows


def test_first_bundle_is_independent_with_replacement_and_keeps_global_rng():
    signal = _signal()
    assert signal.draw_first_bundle(torch.tensor([1.]), 3) == (0, (0, 0, 0, 0))
    rng = torch.get_rng_state().clone()
    draws = [signal.draw_first_bundle(torch.tensor([1., 1.]), seed)
             for seed in range(30)]
    assert draws == [signal.draw_first_bundle(torch.tensor([1., 1.]), seed)
                     for seed in range(30)]
    assert any(first in alternatives for first, alternatives in draws)
    assert any(len(set(alternatives)) < 4 for _, alternatives in draws)
    assert any(first not in alternatives for first, alternatives in draws)
    assert torch.equal(torch.get_rng_state(), rng)


def test_mean_alternative_advantage_has_cost_sign_and_validates_four_values():
    signal = _signal()
    assert signal.mean_alternative_advantage(20., (20., 24., 28., 32.)) == pytest.approx(
        6. / 1791.9045708233343)
    assert signal.mean_alternative_advantage(20., (20.,) * 4) == 0.
    for bad in ((20.,) * 3, (20., 20., float("nan"), 20.), (20., -1., 20., 20.)):
        with pytest.raises(ValueError):
            signal.mean_alternative_advantage(20., bad)


def test_screen_requires_all_240_safe_branches_and_spread_signal():
    signal = _signal()
    rows = _rows()
    assert signal.screen_gate(rows)["passed"] is False
    for scale, index in ((60, 0), (60, 1), (60, 2), (80, 0),
                         (80, 1), (100, 0), (100, 1), (100, 2)):
        row = next(x for x in rows if x["scale"] == scale
                   and x["instance_id"].endswith(f"{index:03d}")
                   and x["replicate"] == 0)
        row["alternative_tardinesses"] = [11.] * 4
        row["raw_advantage"] = 1. / 1791.9045708233343
    verdict = signal.screen_gate(rows)
    assert verdict["passed"] is True
    assert verdict["nonzero_mean_rows"] == 8
    assert verdict["informative_days"] == 8
    assert verdict["informative_scales"] == 3
    for mutant in (rows[:-1], [*rows[:-1], rows[0]]):
        with pytest.raises(ValueError):
            signal.screen_gate(mutant)
    unsafe = copy.deepcopy(rows)
    unsafe[0]["alternative_makespans"][3] = 720.01
    with pytest.raises(ValueError):
        signal.screen_gate(unsafe)
    unsafe = copy.deepcopy(rows)
    unsafe[0]["alternative_makespans"][3] = 720.000000001
    with pytest.raises(ValueError):
        signal.screen_gate(unsafe)
    unsafe = copy.deepcopy(rows)
    unsafe[0].pop("alternative_full_actions")
    with pytest.raises(ValueError):
        signal.screen_gate(unsafe)
    unsafe = copy.deepcopy(rows)
    unsafe[0]["sampled_first_pair"] = [1, 0]
    with pytest.raises(ValueError):
        signal.screen_gate(unsafe)
    unsafe = copy.deepcopy(rows)
    unsafe[0]["seed"] += 1
    with pytest.raises(ValueError):
        signal.screen_gate(unsafe)
    unsafe = copy.deepcopy(rows)
    unsafe[0]["replicate"] = 0.0
    with pytest.raises(ValueError):
        signal.screen_gate(unsafe)


def test_real_complete_branches_replay_without_parent_or_global_rng_mutation():
    torch.set_num_threads(1)
    sample = day("train-60-000", n=2)
    model, schema, _ = fixture(n=2)
    model.eval()
    before = {key: value.clone() for key, value in model.state_dict().items()}
    rng = torch.get_rng_state().clone()
    buffer = RolloutBuffer()
    first = _signal().multi_alt_rollout(model, sample, schema, seed=171,
                                       buffer=buffer)
    again = _signal().multi_alt_rollout(model, sample, schema, seed=171,
                                       buffer=RolloutBuffer())
    assert first == again
    assert len(buffer) == sample.n_tasks
    assert sum(item.done for item in buffer.entries) == 1
    assert len(first["alternative_tardinesses"]) == 4
    assert len(first["alternative_full_actions"]) == 4
    assert first["sampled_first_pair"] == first["original_action"]
    assert all(value <= 720 for value in first["alternative_makespans"])
    assert first["original_makespan"] <= 720
    assert first["filtered_candidates"] == 0
    assert np.isfinite(first["raw_advantage"])
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
    assert torch.equal(torch.get_rng_state(), rng)


def test_gate_is_single_use_and_refuses_elapsed_window_before_input_read(tmp_path):
    signal = _signal()
    output = tmp_path / "results" / signal.SCREEN_RUN
    output.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        signal.run_gate(tmp_path, run_name=signal.SCREEN_RUN,
                        epoch=signal.SCREEN_EPOCH, deadline=signal.SCREEN_DEADLINE,
                        no_new_compute=signal.SCREEN_NO_NEW_COMPUTE,
                        seed=signal.SEED, owner_nonce="not-owner",
                        clock=lambda: signal.SCREEN_EPOCH + 1)
    assert list(output.iterdir()) == []

    other = tmp_path / "other"
    with pytest.raises(ValueError):
        signal.run_gate(other, run_name="ppo_first_multi_alt_other",
                        epoch=signal.SCREEN_EPOCH, deadline=signal.SCREEN_DEADLINE,
                        no_new_compute=signal.SCREEN_NO_NEW_COMPUTE,
                        seed=signal.SEED, clock=lambda: signal.SCREEN_EPOCH + 1)
    assert not (other / "results").exists()


def test_new_screen_identity_has_independent_budget_and_existing_sealed_sources(tmp_path):
    signal = _signal()
    name = signal.SCREEN_RUN
    epoch, deadline, cutoff = signal.SCREEN_EPOCH, signal.SCREEN_DEADLINE, signal.SCREEN_NO_NEW_COMPUTE
    with pytest.raises(FileNotFoundError):
        signal.run_gate(tmp_path, run_name=name, epoch=epoch, deadline=deadline,
                        no_new_compute=cutoff, seed=17101701, clock=lambda: cutoff)
    assert not (tmp_path / "results" / name).exists()
    project = __import__("pathlib").Path(__file__).resolve().parents[2]
    assert all(path.is_file() for path in signal.source_paths(project))


def _untrusted_gate_fixture(tmp_path, monkeypatch):
    signal = _signal()
    root = tmp_path
    stage = root / "diagnostics" / signal.SCREEN_RUN
    stage.mkdir(parents=True)
    nonce = "test-owner"
    signal.atomic_json(stage / "owner.claim", {"pid": os.getpid(), "nonce": nonce})
    signal.atomic_json(stage / "owner_identity.json", {"actual_pid": os.getpid(), "nonce": nonce})
    signal.atomic_json(stage / "budget.json", {"owner_pid": os.getpid(), "status": "running"})
    config_dir = root / "configs"
    config_dir.mkdir()
    for name in ("train_day_v2.yaml", "synthetic_day_v2.yaml", "base.yaml"):
        (config_dir / name).write_text(name, encoding="utf-8")
    processed = root / "data" / "processed"
    processed.mkdir(parents=True)
    checkpoints = root / "checkpoints"
    checkpoints.mkdir()
    parent = checkpoints / "best_validation.pt"
    parent.write_bytes(b"test parent")
    (processed / "normalization.json").write_text("{}", encoding="utf-8")
    (processed / "audit_after.json").write_text("{}", encoding="utf-8")
    records = []
    for scale in (60, 80, 100):
        for index in range(100):
            identifier = f"train-{scale}-{index:03d}"
            instance_path = f"instances/{identifier}.pkl"
            path = processed / instance_path
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"untrusted pickle")
            records.append({"instance_id": identifier, "split": "train",
                            "instance_path": instance_path})
    signal.atomic_json(processed / "manifest.json", {"records": records})
    source = root / "source.py"
    source.write_text("source", encoding="utf-8")
    config = SimpleNamespace(processed_dir=processed, checkpoints_dir=checkpoints,
                             improvement={"day_data_config": str(config_dir / "synthetic_day_v2.yaml")})
    monkeypatch.setattr(signal.ExperimentConfig, "load", lambda path: config)
    monkeypatch.setattr(signal, "source_paths", lambda path: (source,))
    actual_sha = signal.sha
    monkeypatch.setattr(signal, "sha", lambda path: signal.PARENT_SHA if Path(path) == parent
                        else actual_sha(path))
    return signal, root, config, nonce


def test_gate_rejects_untrusted_manifest_before_any_instance_unpickle(tmp_path, monkeypatch):
    signal, root, _, nonce = _untrusted_gate_fixture(tmp_path, monkeypatch)
    called = []
    def forbid_pickle(*args):
        called.append(True)
        raise AssertionError("pickle was loaded before manifest authentication")
    monkeypatch.setattr(signal, "load_day_instances", forbid_pickle)
    monkeypatch.setattr(signal, "authenticate_sealed_parent", lambda *args: (_ for _ in ()).throw(
        ValueError("stored approval rejects manifest")), raising=False)
    with pytest.raises(ValueError, match="stored approval rejects manifest"):
        signal.run_gate(root, run_name=signal.SCREEN_RUN, epoch=signal.SCREEN_EPOCH,
                        deadline=signal.SCREEN_DEADLINE,
                        no_new_compute=signal.SCREEN_NO_NEW_COMPUTE,
                        seed=signal.SEED, owner_nonce=nonce,
                        clock=lambda: signal.SCREEN_EPOCH + 1)
    assert called == []


def test_screen_input_paths_include_all_train_and_config_dependencies(tmp_path, monkeypatch):
    signal, root, config, _ = _untrusted_gate_fixture(tmp_path, monkeypatch)
    manifest = json.loads((config.processed_dir / "manifest.json").read_text(encoding="utf-8"))
    paths = signal.screen_input_paths(root, config, manifest)
    names = {str(path.relative_to(root)).replace("\\", "/") for path in paths}
    assert "configs/train_day_v2.yaml" in names
    assert "configs/base.yaml" in names
    assert "configs/synthetic_day_v2.yaml" in names
    assert "data/processed/audit_after.json" in names
    assert "data/processed/normalization.json" in names
    assert "data/processed/manifest.json" in names
    assert "checkpoints/best_validation.pt" in names
    assert len([name for name in names if name.startswith("data/processed/instances/")]) == 300
    assert len(paths) == len(names)


def test_owned_screen_closes_budget_once_and_never_restarts(tmp_path, monkeypatch):
    signal = _signal()
    name = signal.SCREEN_RUN
    epoch, deadline, cutoff = signal.SCREEN_EPOCH, signal.SCREEN_DEADLINE, signal.SCREEN_NO_NEW_COMPUTE
    stage = tmp_path / "diagnostics" / name
    stage.mkdir(parents=True)
    budget = {"epoch": epoch, "deadline": deadline, "limit_seconds": 14400,
              "no_new_compute": cutoff, "elapsed_seconds": 0,
              "session_start_utc": None, "sessions": 0,
              "owner_pid": None, "complete": False, "status": "planned"}
    (stage / "budget.json").write_text(json.dumps(budget), encoding="utf-8")

    def fake_gate(root, **kwargs):
        running = json.loads((stage / "budget.json").read_text(encoding="utf-8"))
        assert running["sessions"] == 1 and running["status"] == "running"
        assert running["owner_pid"] > 0
        assert kwargs["run_name"] == name
        return {"passed": False, "rows": 48, "branches": 240}

    monkeypatch.setattr(signal, "run_gate", fake_gate)
    assert signal.run_screen_owned(tmp_path, clock=lambda: epoch + 10) == 0
    closed = json.loads((stage / "budget.json").read_text(encoding="utf-8"))
    assert closed["session_start_utc"] is None
    assert closed["owner_pid"] is None
    assert closed["status"] == "gate_failed_no_training"
    assert closed["sessions"] == 1
    with pytest.raises(FileExistsError):
        signal.run_screen_owned(tmp_path, clock=lambda: epoch + 20)


def test_owned_screen_refuses_expired_stage_before_claim(tmp_path):
    signal = _signal()
    name = signal.SCREEN_RUN
    stage = tmp_path / "diagnostics" / name
    stage.mkdir(parents=True)
    budget = {"epoch": signal.SCREEN_EPOCH, "deadline": signal.SCREEN_DEADLINE,
              "limit_seconds": 14400, "no_new_compute": signal.SCREEN_NO_NEW_COMPUTE,
              "elapsed_seconds": 0, "session_start_utc": None,
              "sessions": 0, "owner_pid": None, "complete": False,
              "status": "planned"}
    (stage / "budget.json").write_text(json.dumps(budget), encoding="utf-8")
    with pytest.raises(TimeoutError):
        signal.run_screen_owned(tmp_path, clock=lambda: signal.SCREEN_NO_NEW_COMPUTE)
    assert json.loads((stage / "budget.json").read_text(encoding="utf-8")) == budget


def test_existing_atomic_owner_claim_blocks_second_screen(tmp_path):
    signal = _signal()
    name = signal.SCREEN_RUN
    stage = tmp_path / "diagnostics" / name
    stage.mkdir(parents=True)
    budget = {"epoch": signal.SCREEN_EPOCH, "deadline": signal.SCREEN_DEADLINE,
              "limit_seconds": 14400, "no_new_compute": signal.SCREEN_NO_NEW_COMPUTE,
              "elapsed_seconds": 0, "session_start_utc": None, "sessions": 0,
              "owner_pid": None, "complete": False, "status": "planned"}
    (stage / "budget.json").write_text(json.dumps(budget), encoding="utf-8")
    (stage / "owner.claim").write_text("other owner", encoding="utf-8")
    with pytest.raises(FileExistsError):
        signal.run_screen_owned(tmp_path, clock=lambda: signal.SCREEN_EPOCH + 10)
    assert json.loads((stage / "budget.json").read_text(encoding="utf-8")) == budget


def _closed_screen_fixture(tmp_path, monkeypatch):
    signal = _signal()
    name = signal.SCREEN_RUN
    stage = tmp_path / "diagnostics" / name
    output = tmp_path / "results" / name
    stage.mkdir(parents=True)
    output.mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "train_day_v2.yaml").write_text("fixture", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    (processed / "manifest.json").write_text('{"records": []}', encoding="utf-8")
    monkeypatch.setattr(signal.ExperimentConfig, "load", lambda path:
                        SimpleNamespace(processed_dir=processed,
                                        checkpoints_dir=tmp_path / "checkpoints"))
    monkeypatch.setattr(signal, "authenticate_sealed_parent", lambda *args: None)
    source = tmp_path / "source.py"
    source.write_text("frozen", encoding="utf-8")
    monkeypatch.setattr(signal, "source_paths", lambda root: (source,))
    inputs = tmp_path / "input.json"
    inputs.write_text("frozen input", encoding="utf-8")
    sources = {str(source): signal.sha(source)}
    sealed_inputs = {str(inputs): signal.sha(inputs)}
    monkeypatch.setattr(signal, "screen_input_paths", lambda root, config, manifest: (inputs,),
                        raising=False)
    signal.atomic_json(stage / "source_gate.json", sources)
    signal.atomic_json(stage / "input_gate.json", {"hashes": sealed_inputs})
    rows = _rows()
    for i, row in enumerate(rows):
        signal.atomic_json(output / f"gate-{i:03d}.json", row)
    report = signal.screen_gate(rows)
    report.update(source_sha256=sources, input_sha256=sealed_inputs,
                  gate_rows=48, validation_days_read=False,
                  training_started=False)
    signal.atomic_json(output / "gate_report.json", report)
    signal.atomic_json(output / "summary.json", {
        "run": name, "status": "gate_failed_no_training", "complete": False,
        "gate_passed": False, "gate_report_sha256": signal.sha(output / "gate_report.json"),
        "rows_completed": 48, "training_started": False,
        "safety_verified": True,
        "validation_days_read": False, "test_days_read": False,
    })
    signal.atomic_json(stage / "owner_identity.json",
                       {"actual_pid": 9021, "nonce": "fixed-test-nonce"})
    signal.atomic_json(stage / "owner_exit.json",
                       {"actual_pid": 9021, "session_id": 123,
                        "returncode": 0, "nonce": "fixed-test-nonce",
                        "observed_after_wait": True})
    signal.atomic_json(stage / "budget.json", {
        "epoch": signal.SCREEN_EPOCH, "deadline": signal.SCREEN_DEADLINE,
        "limit_seconds": 14400, "no_new_compute": signal.SCREEN_NO_NEW_COMPUTE,
        "elapsed_seconds": 100, "session_start_utc": None,
        "sessions": 1, "owner_pid": None, "complete": False,
        "status": "gate_failed_no_training"})
    return signal, stage, output, source


def test_root_finalizes_safe_negative_screen_only_after_matching_actual_exit(tmp_path, monkeypatch):
    signal, stage, output, _ = _closed_screen_fixture(tmp_path, monkeypatch)
    result = signal.finalize_screen(tmp_path, observed_session=123,
                                    observed_pid=9021, observed_returncode=0,
                                    expected_source_gate_sha256=signal.sha(stage / "source_gate.json"),
                                    clock=lambda: signal.SCREEN_EPOCH + 120)
    assert result == {"complete": True, "screen_passed": False}
    budget = json.loads((stage / "budget.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert budget["complete"] is True and budget["session_start_utc"] is None
    assert summary["owner_exit_verified"] is True
    assert summary["formal_training_started"] is False
    assert "aggregate" not in summary


def test_root_screen_mismatch_fail_closes_without_positive_result(tmp_path, monkeypatch):
    signal, stage, output, source = _closed_screen_fixture(tmp_path, monkeypatch)
    source.write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError):
        signal.finalize_screen(tmp_path, observed_session=123,
                               observed_pid=9021, observed_returncode=0,
                               expected_source_gate_sha256=signal.sha(stage / "source_gate.json"),
                               clock=lambda: signal.SCREEN_EPOCH + 120)
    budget = json.loads((stage / "budget.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert budget["complete"] is False and budget["status"] == "failed"
    assert summary["complete"] is False and summary["status"] == "failed_no_comparison"
    assert "aggregate" not in summary
    assert not (output / "gate_report.json").exists()
    assert (output / "gate_report.unverified.json").exists()


def test_root_refuses_incomplete_consumed_input_inventory(tmp_path, monkeypatch):
    signal, stage, output, _ = _closed_screen_fixture(tmp_path, monkeypatch)
    original = tmp_path / "input.json"
    omitted = tmp_path / "omitted.json"
    omitted.write_text("actual consumed bytes", encoding="utf-8")
    monkeypatch.setattr(signal, "screen_input_paths", lambda root, config, manifest:
                        (original, omitted), raising=False)
    with pytest.raises(ValueError, match="input|identity|seal"):
        signal.finalize_screen(tmp_path, observed_session=123,
                               observed_pid=9021, observed_returncode=0,
                               expected_source_gate_sha256=signal.sha(stage / "source_gate.json"),
                               clock=lambda: signal.SCREEN_EPOCH + 120)
    assert json.loads((stage / "budget.json").read_text())["status"] == "failed"
    assert not (output / "gate_report.json").exists()


def test_root_refuses_missing_actual_wait_and_status_disagreement(tmp_path, monkeypatch):
    signal, stage, output, _ = _closed_screen_fixture(tmp_path, monkeypatch)
    (stage / "owner_exit.json").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        signal.finalize_screen(tmp_path, observed_session=123,
                               observed_pid=9021, observed_returncode=0,
                               expected_source_gate_sha256=signal.sha(stage / "source_gate.json"),
                               clock=lambda: signal.SCREEN_EPOCH + 120)
    assert json.loads((stage / "budget.json").read_text())["status"] == "failed"

    other = tmp_path / "other"
    signal, stage, output, _ = _closed_screen_fixture(other, monkeypatch)
    budget = json.loads((stage / "budget.json").read_text())
    budget["status"] = "gate_passed_pending_exit"
    signal.atomic_json(stage / "budget.json", budget)
    with pytest.raises(ValueError):
        signal.finalize_screen(other, observed_session=123,
                               observed_pid=9021, observed_returncode=0,
                               expected_source_gate_sha256=signal.sha(stage / "source_gate.json"),
                               clock=lambda: signal.SCREEN_EPOCH + 120)
    assert json.loads((stage / "budget.json").read_text())["status"] == "failed"
