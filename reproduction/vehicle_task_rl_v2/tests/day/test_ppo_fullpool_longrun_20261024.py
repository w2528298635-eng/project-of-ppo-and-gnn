"""One-use full-pool runtime cannot leak holdout days or publish partial work."""

from collections import Counter
from pathlib import Path
import importlib
import json
import random

import numpy as np
import pytest
import torch


def stage():
    return importlib.import_module("experiments.ppo_fullpool_longrun_20261024")


def test_validation_partitions_are_disjoint_and_never_test():
    from tests.day.test_ppo_signal_kernel import day
    from dataclasses import replace
    from vehicle_task_rl.domain import DatasetSplit

    days = [replace(day(f"validation-{scale}-{index:03d}", n=4),
                    split=DatasetSplit.VALIDATION)
            for scale in (60, 80, 100) for index in range(15)]
    select, gate = stage().validation_partitions(days)
    assert len(select) == 15 and len(gate) == 30
    assert [d.instance_id for d in select] == [
        f"validation-{scale}-{index:03d}"
        for scale in (60, 80, 100) for index in range(5)]
    assert set(d.instance_id for d in select).isdisjoint(
        d.instance_id for d in gate)
    with pytest.raises(ValueError):
        stage().validation_partitions(days[:-1])
    with pytest.raises(ValueError):
        stage().validation_partitions([replace(d, split=DatasetSplit.TEST)
                                       for d in days])


def test_budget_requires_fresh_original_epoch_and_sufficient_tail():
    runtime = stage()
    clean = {"epoch": runtime.EPOCH, "deadline": runtime.DEADLINE,
             "no_new_compute": runtime.NO_NEW_COMPUTE,
             "limit_seconds": 43200, "status": "planned", "sessions": 0,
             "owner_pid": None, "session_start_utc": None,
             "elapsed_seconds": 0}
    assert runtime.fresh_budget(clean, now=runtime.EPOCH + 10, stage_clean=True)
    with pytest.raises(FileExistsError):
        runtime.fresh_budget(dict(clean, sessions=1), now=runtime.EPOCH + 10,
                             stage_clean=True)
    with pytest.raises(FileExistsError):
        runtime.fresh_budget(clean, now=runtime.EPOCH + 10, stage_clean=False)
    with pytest.raises(TimeoutError):
        runtime.fresh_budget(clean, now=runtime.NO_NEW_COMPUTE, stage_clean=True)


def test_prior_inventory_excludes_only_new_stage_and_seals_old_controls(tmp_path):
    root = tmp_path
    old = root / "results/old_stage/endpoints.json"
    new = root / "results/ppo_fullpool_longrun_20261024/summary.json"
    old_control = root / "diagnostics/old_stage/protocol.json"
    new_control = root / "diagnostics/ppo_fullpool_longrun_20261024/budget.json"
    old_smoke = root / "results/old_stage/inputs/smoke-test-001.pkl"
    for path in (old, new, old_control, new_control, old_smoke):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    paths = set(stage().prior_paths(root))
    assert old in paths and old_control in paths
    assert new not in paths and new_control not in paths
    assert old_smoke not in paths


def test_update_chain_rejects_missing_duplicate_or_reordered_update(tmp_path):
    runtime = stage()
    plan = runtime.core.schedule(runtime.core.SEED)
    root = tmp_path
    (root / "updates").mkdir()
    previous = "0" * 64
    counts = Counter()
    for update in range(1, 101):
        indices = list(plan[(update - 1) * 16:update * 16])
        counts.update(indices)
        row = {"update": update, "indices": indices,
               "counts": [counts[i] for i in range(300)],
               "previous_sha256": previous,
               "complete_episodes": 16, "transitions": 960,
               "optimization": {"optimized_transitions": 32.,
                                "optimization_coverage": 0.5,
                                "trigger_minibatch_kl": 0.031,
                                "full_buffer_kl_after": 0.012}}
        path = root / "updates" / f"update-{update:04d}.json"
        path.write_text(json.dumps(row), encoding="utf-8")
        previous = runtime.sha(path)
    assert runtime.verify_update_chain(root, plan) == previous
    (root / "updates/update-0040.json").unlink()
    with pytest.raises(ValueError):
        runtime.verify_update_chain(root, plan)


def test_publication_gate_requires_actual_exit_nonce_clear_locks_and_budget():
    runtime = stage()
    budget = {"epoch": runtime.EPOCH, "deadline": runtime.DEADLINE,
              "status": "pending_owner_exit", "sessions": 1,
              "owner_pid": None, "session_start_utc": None,
              "elapsed_seconds": 6000.}
    summary = {"status": "verified_pending_owner_exit", "complete": False,
               "training_complete": True, "safety_verified": True,
               "formal_data_modified": False, "updates_completed": 100,
               "test_days_read": False}
    witness = {"session_id": 123, "actual_pid": 456,
               "returncode": 0, "nonce": "abc"}
    args = dict(observed_session=123, observed_pid=456,
                observed_returncode=0, expected_nonce="abc",
                locks_clear=True, owner_process_alive=False,
                now=runtime.EPOCH + 7000)
    assert runtime.publication_gate(summary, budget, witness, **args)
    for bad in (dict(args, observed_pid=999), dict(args, locks_clear=False),
                dict(args, expected_nonce="wrong"),
                dict(args, now=runtime.DEADLINE - 1199)):
        with pytest.raises((ValueError, TimeoutError)):
            runtime.publication_gate(summary, budget, witness, **bad)


def test_last_write_publication_crash_leaves_no_aggregate(tmp_path):
    runtime = stage()
    stage_dir = tmp_path / "diagnostics"
    output = tmp_path / "results"
    stage_dir.mkdir()
    output.mkdir()
    budget = {"status": "pending_owner_exit", "complete": False,
              "elapsed_seconds": 100.}
    summary = {"status": "verified_pending_owner_exit", "complete": False}
    (stage_dir / "budget.json").write_text(json.dumps(budget), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    def fail_before_summary():
        raise RuntimeError("injected interruption")

    with pytest.raises(RuntimeError, match="injected interruption"):
        runtime.commit_publication(stage_dir, output,
                                   {"screen_passed": False},
                                   elapsed=200., before_summary=fail_before_summary)
    remaining = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert remaining["complete"] is False
    assert "aggregate" not in remaining


def test_original_day_receipt_rejects_duplicate_missing_or_over720_task():
    runtime = stage()
    rows = [{"instance_id": "train-60-000", "complete": True,
             "makespan": 719., "total_tardiness": 4.,
             "filtered_candidates": 0,
             "actions": [[0, 0], [1, 1], [0, 2], [1, 3]]}]
    assert runtime.validate_original_rows(rows, ["train-60-000"], [4])
    for wrong in (dict(rows[0], makespan=721.),
                  dict(rows[0], filtered_candidates=1),
                  dict(rows[0], actions=[[0, 0], [1, 1], [0, 1], [1, 3]])):
        with pytest.raises(ValueError):
            runtime.validate_original_rows([wrong], ["train-60-000"], [4])


def test_milestone_requires_66_finite_tensors_and_sealed_pointer(tmp_path):
    runtime = stage()
    weights = {f"layer.{number}": torch.tensor([float(number)])
               for number in range(66)}
    digest = runtime.save_milestone(tmp_path, update=20,
                                    model_state=weights,
                                    optimizer_state={"state": {}, "param_groups": []},
                                    exposure=[1] * 300)
    assert len(digest) == 64
    assert runtime.verify_milestone(tmp_path, update=20,
                                    expected_pointer_sha256=digest)["update"] == 20
    with pytest.raises(FileExistsError):
        runtime.save_milestone(tmp_path, update=20, model_state=weights,
                               optimizer_state={}, exposure=[1] * 300)
    with pytest.raises(ValueError):
        runtime.save_milestone(tmp_path, update=40,
                               model_state=dict(weights, **{"layer.1": torch.tensor([float("nan")])}),
                               optimizer_state={}, exposure=[1] * 300)


def test_candidate_receipt_accepts_only_selection15_and_frozen_milestones():
    runtime = stage()
    rows = [{"instance_id": f"validation-{scale}-{index:03d}",
             "total_tardiness": 10., "makespan": 719.,
             "complete": True, "blocked_candidate_count": 0,
             "actions": [[0, task] for task in range(scale)]}
            for scale in (60, 80, 100) for index in range(5)]
    receipt = runtime.candidate_receipt(20, {"days": rows,
                                              "total_tardiness": 150.}, "a" * 64)
    assert receipt["update"] == 20
    assert receipt["selection_tardiness"] == 150.
    with pytest.raises(ValueError):
        runtime.candidate_receipt(20, {"days": rows + [rows[0]],
                                       "total_tardiness": 160.}, "a" * 64)
    with pytest.raises(ValueError):
        runtime.candidate_receipt(20, {"days": rows,
                                       "total_tardiness": 150., "gate": []}, "a" * 64)


def test_one_real_update_uses_complete_original_buffer_and_fresh_optimizer():
    from tests.day.test_ppo_signal_kernel import day, fixture
    from vehicle_task_rl.models.actor_critic import HeteroActorCritic
    torch.set_num_threads(1)
    runtime = stage()
    _, schema, graph = fixture(n=4)
    parent = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1],
                               8, 2, 3)
    assert len(parent.state_dict()) == 66
    arm = runtime.core.make_ppo(parent, schema)
    result = runtime.run_update(arm, (day("train-60-000", n=4),), schema,
                                [0], update=1, seed=24102301,
                                should_stop=lambda: False)
    assert result["transitions"] == 4
    assert result["complete_episodes"] == 1
    assert result["rows"][0]["complete"] is True
    assert result["optimization"]["optimized_transitions"] > 0
    assert result["optimization"]["optimization_coverage"] > 0


def test_screen_from_endpoints_aligns_original_ids_and_rejects_missing_gate():
    runtime = stage()
    train_ids = [f"train-{scale}-{index:03d}"
                 for scale in (60, 80, 100) for index in range(10)]
    selection_ids = [f"validation-{scale}-{index:03d}"
                     for scale in (60, 80, 100) for index in range(5)]
    gate_ids = [f"validation-{scale}-{index:03d}"
                for scale in (60, 80, 100) for index in range(5, 15)]
    def endpoint(ids, amount):
        return {"days": [{"instance_id": identity,
                           "total_tardiness": amount, "makespan": 719.,
                           "complete": True, "blocked_candidate_count": 0,
                           "actions": [[0, task] for task in range(
                               int(identity.split("-")[1]))]}
                          for identity in ids],
                "total_tardiness": len(ids) * amount}
    endpoints = {
        "baseline": {"train30": endpoint(train_ids, 10.),
                     "selection15": endpoint(selection_ids, 10.),
                     "gate30": endpoint(gate_ids, 10.)},
        "selected": {"train30": endpoint(train_ids, 9.9),
                     "selection15": endpoint(selection_ids, 9.9),
                     "gate30": endpoint(gate_ids, 9.7)}}
    assert runtime.screen_from_endpoints(20, endpoints)["passed"] is True
    with pytest.raises(ValueError):
        runtime.screen_from_endpoints(20, dict(endpoints, selected=dict(
            endpoints["selected"], gate30=endpoint(gate_ids[:-1], 9.7))))
    unsafe = endpoint(gate_ids, 9.7)
    unsafe["days"][0]["makespan"] = 721.
    with pytest.raises(ValueError):
        runtime.screen_from_endpoints(20, dict(endpoints, selected=dict(
            endpoints["selected"], gate30=unsafe)))


def test_expired_owner_gate_never_creates_claim_or_results(tmp_path):
    runtime = stage()
    stage_dir = tmp_path / "diagnostics" / runtime.RUN
    stage_dir.mkdir(parents=True)
    budget = {"epoch": runtime.EPOCH, "deadline": runtime.DEADLINE,
              "no_new_compute": runtime.NO_NEW_COMPUTE,
              "limit_seconds": 43200, "status": "planned", "sessions": 0,
              "owner_pid": None, "session_start_utc": None,
              "elapsed_seconds": 0.}
    (stage_dir / "budget.json").write_text(json.dumps(budget), encoding="utf-8")
    with pytest.raises(TimeoutError):
        runtime.run_owned(tmp_path, clock=lambda: runtime.NO_NEW_COMPUTE)
    assert not (stage_dir / "owner.claim").exists()
    assert not (tmp_path / "results" / runtime.RUN).exists()


def test_finalizer_wrong_witness_does_not_publish(tmp_path):
    runtime = stage()
    stage_dir = tmp_path / "diagnostics" / runtime.RUN
    output = tmp_path / "results" / runtime.RUN
    stage_dir.mkdir(parents=True)
    output.mkdir(parents=True)
    (stage_dir / "budget.json").write_text(json.dumps({
        "epoch": runtime.EPOCH, "deadline": runtime.DEADLINE,
        "status": "pending_owner_exit", "sessions": 1,
        "owner_pid": None, "session_start_utc": None,
        "elapsed_seconds": 100.}), encoding="utf-8")
    (stage_dir / "owner_identity.json").write_text(json.dumps({
        "actual_pid": 456, "nonce": "abc"}), encoding="utf-8")
    (stage_dir / "owner_exit.json").write_text(json.dumps({
        "session_id": 123, "actual_pid": 456,
        "returncode": 0, "nonce": "abc"}), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps({
        "status": "verified_pending_owner_exit", "complete": False,
        "training_complete": True, "safety_verified": True,
        "formal_data_modified": False, "updates_completed": 100,
        "test_days_read": False}), encoding="utf-8")
    with pytest.raises(ValueError):
        runtime.finalize(tmp_path, observed_session=999, observed_pid=456,
                         observed_returncode=0,
                         expected_source_gate_sha256="0" * 64,
                         extra_reserve=1200., clock=lambda: runtime.EPOCH + 100)
    assert "aggregate" not in json.loads((output / "summary.json").read_text(encoding="utf-8"))


def test_protected_manifest_excludes_test_bytes_but_keeps_other_rows():
    runtime = stage()
    rows = [{"path": "data/synthetic/real_templates_v1/instances/test/test-60-001.pkl",
             "sha256": "a" * 64},
            {"path": "results/old/inputs/smoke-test-001.pkl",
             "sha256": "d" * 64},
            {"path": "data/synthetic/real_templates_v1/instances/train/train-60-001.pkl",
             "sha256": "b" * 64},
            {"path": "data/synthetic/real_templates_v1/instances/validation/validation-60-001.pkl",
             "sha256": "c" * 64}]
    kept, skipped = runtime.exclude_test_manifest_rows(rows)
    assert skipped == 2
    assert [row["sha256"] for row in kept] == ["b" * 64, "c" * 64]


def test_seed_runtime_controls_optimizer_order_independent_of_prior_rng():
    runtime = stage()
    torch_before = torch.get_rng_state()
    numpy_before = np.random.get_state()
    python_before = random.getstate()
    cuda_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    try:
        torch.manual_seed(7)
        np.random.seed(7)
        random.seed(7)
        runtime.seed_runtime(24102301)
        first = (torch.randperm(20).tolist(), np.random.permutation(20).tolist(),
                 random.random())
        torch.manual_seed(999)
        np.random.seed(999)
        random.seed(999)
        runtime.seed_runtime(24102301)
        second = (torch.randperm(20).tolist(), np.random.permutation(20).tolist(),
                  random.random())
        assert first == second
        if torch.cuda.is_available():
            torch.manual_seed(999)
            runtime.seed_runtime(24102301)
            cuda_first = torch.randperm(20, device="cuda").cpu().tolist()
            torch.manual_seed(7)
            runtime.seed_runtime(24102301)
            assert torch.randperm(20, device="cuda").cpu().tolist() == cuda_first
    finally:
        torch.set_rng_state(torch_before)
        np.random.set_state(numpy_before)
        random.setstate(python_before)
        if cuda_before:
            torch.cuda.set_rng_state_all(cuda_before)

