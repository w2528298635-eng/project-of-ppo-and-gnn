"""New durable worker may not fall through to the old seed, run or graph."""

from importlib import import_module
import json
from types import SimpleNamespace

import pytest
import torch

from tests.day.test_ppo_signal_kernel import fixture
from experiments import ppo_fullpool_longrun_core_20261023 as core


def worker():
    return import_module("experiments.ppo_successor_breadth_worker_20261030")


def test_two_arms_have_new_run_identity_and_exact_k0_entropy():
    parent, schema, _ = fixture(n=18)
    module = worker()
    assert module.RUN == "ppo_successor_breadth_20261030"
    assert module.ARM_BREADTH == {"k5": 5, "k16": 16}
    for arm, k in module.ARM_BREADTH.items():
        state = module.make_arm(parent, schema, arm)
        assert state["top_k"] == state["ppo"].top_k == k
        assert state["ppo"].entropy_coefficient == 0
        assert state["optimizer"].state == {}


def test_update_dispatch_rejects_mismatched_arm_k_before_sampling():
    module = worker()
    with pytest.raises(ValueError, match="breadth"):
        module.run_update({"top_k": 5}, (), None, (), update=1,
                          seed=30103001, should_stop=lambda: False,
                          arm="k16")


def test_new_schedule_rejects_old_seed_and_wrong_plan_before_any_write(tmp_path):
    module = worker()
    assert module.SEED == 30103001
    assert core.schedule(module.SEED) != core.schedule(core.SEED)
    with pytest.raises(ValueError):
        module.run_training_arm(
            tmp_path, arm="k5", parent=None, schema=None,
            training=[None] * 300, selection=[None] * 15,
            plan=core.schedule(core.SEED), should_stop=lambda: False)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("arm,top_k", [("k5", 5), ("k16", 16)])
def test_new_arm_commits_one_complete_update_with_bound_width_and_refuses_replay(
        tmp_path, arm, top_k):
    module = worker()
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    model = torch.nn.Sequential(*(torch.nn.Linear(1, 1) for _ in range(33)))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
    counts = [0] * 300
    run = f"{module.RUN}/{arm}"
    journal.commit_update(
        tmp_path, update=0, previous_sha256="0" * 64,
        receipt={"run": run, "top_k": top_k, "update": 0, "indices": [],
                 "counts": counts, "previous_sha256": "0" * 64},
        model_state=model.state_dict(), optimizer_state=optimizer.state_dict(),
        exposure=counts)
    days = [SimpleNamespace(instance_id=f"train-60-{index:03d}", n_tasks=1)
            for index in range(300)]
    plan = tuple(range(16))
    observed = []

    def completed(arm_state, training, schema, indices, *, update, seed,
                  should_stop, arm):
        observed.append((arm_state["top_k"], arm, seed, tuple(indices)))
        return {"update": update, "complete_episodes": 16,
                "transitions": 16,
                "rows": [{"instance_id": training[index].instance_id,
                          "complete": True, "filtered_candidates": 0,
                          "makespan": 700., "total_tardiness": 0.,
                          "actions": [(0, 0)]} for index in indices],
                "optimization": {"optimized_transitions": 16,
                                 "optimization_coverage": 1.,
                                 "full_buffer_diagnostics_complete": 1}}

    committed = module.commit_training_update(
        tmp_path, {"model": model, "optimizer": optimizer, "top_k": top_k},
        run=run, plan=plan, update=1, training=days, schema=None,
        should_stop=lambda: False, arm=arm, update_fn=completed)
    assert observed == [(top_k, arm, module.SEED, plan)]
    assert committed["receipt"]["top_k"] == top_k
    assert committed["exposure"][:16] == [1] * 16
    assert module.resume_position(tmp_path, run=run, schedule=plan) == 2
    with pytest.raises(ValueError, match="repeat or skip"):
        module.commit_training_update(
            tmp_path, {"model": model, "optimizer": optimizer, "top_k": top_k},
            run=run, plan=plan, update=1, training=days, schema=None,
            should_stop=lambda: False, arm=arm, update_fn=completed)


def test_incomplete_new_arm_update_cannot_advance_pointer(tmp_path):
    module = worker()
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    model = torch.nn.Sequential(*(torch.nn.Linear(1, 1) for _ in range(33)))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
    counts = [0] * 300
    run = f"{module.RUN}/k16"
    journal.commit_update(
        tmp_path, update=0, previous_sha256="0" * 64,
        receipt={"run": run, "top_k": 16, "update": 0, "indices": [],
                 "counts": counts, "previous_sha256": "0" * 64},
        model_state=model.state_dict(), optimizer_state=optimizer.state_dict(),
        exposure=counts)
    days = [SimpleNamespace(instance_id=f"train-60-{index:03d}", n_tasks=1)
            for index in range(300)]

    def incomplete(arm_state, training, schema, indices, *, update, seed,
                   should_stop, arm):
        return {"update": update, "complete_episodes": 16,
                "transitions": 16,
                "rows": [{"instance_id": training[index].instance_id,
                          "complete": True, "filtered_candidates": 0,
                          "makespan": 721., "total_tardiness": 0.,
                          "actions": [(0, 0)]} for index in indices],
                "optimization": {"optimized_transitions": 16,
                                 "optimization_coverage": 1.,
                                 "full_buffer_diagnostics_complete": 1}}

    with pytest.raises(ValueError, match="over720"):
        module.commit_training_update(
            tmp_path, {"model": model, "optimizer": optimizer, "top_k": 16},
            run=run, plan=tuple(range(16)), update=1, training=days,
            schema=None, should_stop=lambda: False, arm="k16",
            update_fn=incomplete)
    assert module.resume_position(
        tmp_path, run=run, schedule=tuple(range(16))) == 1


def test_six_selection_candidates_are_required_before_choice(tmp_path, monkeypatch):
    module = worker()
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    plan = tuple(range(16))
    run = f"{module.RUN}/k16"
    calls = []

    def verify_chain(folder, *, expected_run, expected_schedule, through):
        calls.append((expected_run, expected_schedule, through))

    def load_at_update(folder, *, expected_run, expected_schedule, update,
                       expected_sha256):
        assert expected_run == run and expected_schedule == plan
        assert expected_sha256 == f"{update:064d}"

    monkeypatch.setattr(journal, "verify_chain", verify_chain)
    monkeypatch.setattr(journal, "load_at_update", load_at_update)
    candidates = tmp_path / "candidates"
    candidates.mkdir()
    for update in core.CHECKPOINT_UPDATES:
        ids = [f"validation-{scale}-{index:03d}"
               for scale in (60, 80, 100) for index in range(5)]
        tardiness = 0. if update == 40 else 1.
        endpoint = {"days": [
            {"instance_id": identifier, "complete": True,
             "blocked_candidate_count": 0, "makespan": 700.,
             "total_tardiness": tardiness,
             "actions": [[0, index] for index in range(int(identifier.split("-")[1]))]}
            for identifier in ids],
            "total_tardiness": len(ids) * tardiness}
        (candidates / f"candidate-{update:04d}.json").write_text(
            json.dumps({"update": update, "selection_tardiness": len(ids) * tardiness,
                        "checkpoint_generation_sha256": f"{update:064d}",
                        "endpoint": endpoint}), encoding="utf-8")
    choice = module.choose_only_after_full(
        tmp_path / "journal", candidates, run=run, plan=plan)
    assert choice["update"] == 40
    assert set(choice["candidate_sha256"]) == {
        str(update) for update in core.CHECKPOINT_UPDATES}
    assert choice["selection_only"] is True and choice["gate_evaluated"] is False
    assert calls == [(run, plan, 100)]
    (candidates / "candidate-0080.json").unlink()
    with pytest.raises(FileNotFoundError):
        module.choose_only_after_full(
            tmp_path / "journal", candidates, run=run, plan=plan)
