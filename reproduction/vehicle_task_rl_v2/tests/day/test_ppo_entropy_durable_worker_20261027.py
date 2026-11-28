"""New entropy worker starts and resumes only from committed state."""

from importlib import import_module
import random
from types import SimpleNamespace
from collections import Counter
import json

import numpy as np
import pytest
import torch


def _weights():
    return {f"parameter_{index:02d}": torch.tensor([float(index)])
            for index in range(66)}


def _initial(journal, folder):
    counts = [0] * 300
    return journal.commit_update(
        folder, update=0, previous_sha256="0" * 64,
        receipt={"run": "new-control", "update": 0, "indices": [],
                 "counts": counts, "previous_sha256": "0" * 64},
        model_state=_weights(), optimizer_state={"state": {}, "param_groups": []},
        exposure=counts)


def test_resume_position_is_one_after_initial_commit_and_never_restarts_zero(tmp_path):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    worker = import_module("experiments.ppo_entropy_durable_worker_20261027")
    _initial(journal, tmp_path)

    assert worker.resume_position(
        tmp_path, run="new-control", schedule=tuple(range(16))) == 1


def test_restore_rng_replays_all_cpu_generators(tmp_path):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    worker = import_module("experiments.ppo_entropy_durable_worker_20261027")
    random.seed(723)
    np.random.seed(723)
    torch.manual_seed(723)
    _initial(journal, tmp_path)
    state = journal.load_committed(
        tmp_path, expected_run="new-control",
        expected_schedule=tuple(range(16)))["state"]
    expected = (random.random(), float(np.random.random()),
                int(torch.randint(0, 1000000, ()).item()))
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)

    worker.restore_rng(state)

    assert (random.random(), float(np.random.random()),
            int(torch.randint(0, 1000000, ()).item())) == expected


def test_arm_has_only_frozen_entropy_difference_and_fresh_adam():
    worker = import_module("experiments.ppo_entropy_durable_worker_20261027")
    parent = torch.nn.Linear(1, 1)
    original = {name: value.detach().clone()
                for name, value in parent.state_dict().items()}

    control = worker.make_arm(parent, None, "control_entropy_001")
    zero = worker.make_arm(parent, None, "zero_entropy_000")

    assert control["ppo"].entropy_coefficient == .01
    assert zero["ppo"].entropy_coefficient == 0.
    assert control["ppo"].clip_ratio == zero["ppo"].clip_ratio == .2
    assert control["ppo"].target_kl == zero["ppo"].target_kl == .02
    assert control["optimizer"].state == zero["optimizer"].state == {}
    assert control["optimizer"] is not zero["optimizer"]
    assert all(torch.equal(control["model"].state_dict()[name], value)
               and torch.equal(zero["model"].state_dict()[name], value)
               for name, value in original.items())


def test_update_commits_exact_sixteen_scheduled_complete_days(tmp_path):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    worker = import_module("experiments.ppo_entropy_durable_worker_20261027")
    model = torch.nn.Sequential(*(torch.nn.Linear(1, 1) for _ in range(33)))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
    initial_counts = [0] * 300
    journal.commit_update(
        tmp_path, update=0, previous_sha256="0" * 64,
        receipt={"run": "new-control", "update": 0, "indices": [],
                 "counts": initial_counts, "previous_sha256": "0" * 64},
        model_state=model.state_dict(), optimizer_state=optimizer.state_dict(),
        exposure=initial_counts)
    training = [SimpleNamespace(instance_id=f"train-60-{index:03d}", n_tasks=1)
                for index in range(300)]
    schedule = tuple(range(16))

    def completed_update(arm_state, days, schema, indices, *, update, seed,
                         should_stop):
        return {"update": update, "complete_episodes": 16,
                "transitions": 16,
                "rows": [{"instance_id": days[index].instance_id,
                          "complete": True, "filtered_candidates": 0,
                          "makespan": 1., "total_tardiness": 0.,
                          "actions": [(0, 0)]} for index in indices],
                "optimization": {"optimized_transitions": 16,
                                 "optimization_coverage": 1.,
                                 "full_buffer_diagnostics_complete": 1}}

    committed = worker.commit_training_update(
        tmp_path, {"model": model, "optimizer": optimizer},
        run="new-control", plan=schedule, update=1,
        training=training, schema=None, should_stop=lambda: False,
        update_fn=completed_update)

    assert committed["receipt"]["indices"] == list(range(16))
    assert committed["exposure"][:16] == [1] * 16
    assert sum(committed["exposure"]) == 16
    assert worker.resume_position(
        tmp_path, run="new-control", schedule=schedule) == 2


def test_incomplete_day_cannot_publish_update(tmp_path):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    worker = import_module("experiments.ppo_entropy_durable_worker_20261027")
    model = torch.nn.Sequential(*(torch.nn.Linear(1, 1) for _ in range(33)))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
    counts = [0] * 300
    journal.commit_update(
        tmp_path, update=0, previous_sha256="0" * 64,
        receipt={"run": "new-control", "update": 0, "indices": [],
                 "counts": counts, "previous_sha256": "0" * 64},
        model_state=model.state_dict(), optimizer_state=optimizer.state_dict(),
        exposure=counts)
    training = [SimpleNamespace(instance_id=f"train-60-{index:03d}", n_tasks=1)
                for index in range(300)]

    def incomplete_update(arm_state, days, schema, indices, *, update, seed,
                          should_stop):
        return {"update": update, "complete_episodes": 16,
                "transitions": 16,
                "rows": [{"instance_id": days[index].instance_id,
                          "complete": True, "filtered_candidates": 0,
                          "makespan": 721., "total_tardiness": 0.,
                          "actions": [(0, 0)]} for index in indices],
                "optimization": {"optimized_transitions": 16,
                                 "optimization_coverage": 1.,
                                 "full_buffer_diagnostics_complete": 1}}

    with pytest.raises(ValueError, match="over720"):
        worker.commit_training_update(
            tmp_path, {"model": model, "optimizer": optimizer},
            run="new-control", plan=tuple(range(16)), update=1,
            training=training, schema=None, should_stop=lambda: False,
            update_fn=incomplete_update)
    assert worker.resume_position(
        tmp_path, run="new-control", schedule=tuple(range(16))) == 1


def _selection15():
    return [SimpleNamespace(instance_id=f"validation-{scale}-{index:03d}")
            for scale in (60, 80, 100) for index in range(5)]


def _endpoint15(tardiness=1.):
    rows = [{"instance_id": day.instance_id, "complete": True,
             "blocked_candidate_count": 0, "makespan": 700.,
             "total_tardiness": tardiness,
             "actions": [(0, task) for task in range(int(day.instance_id.split("-")[1]))]}
            for day in _selection15()]
    return {"days": rows, "total_tardiness": 15 * tardiness}


def test_missing_candidate_recomputes_only_reachable_committed_model(tmp_path):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    worker = import_module("experiments.ppo_entropy_durable_worker_20261027")
    parent = torch.nn.Sequential(*(torch.nn.Linear(1, 1) for _ in range(33)))
    optimizer = torch.optim.Adam(parent.parameters(), lr=3e-5)
    counts = [0] * 300
    first = journal.commit_update(
        tmp_path / "journal", update=0, previous_sha256="0" * 64,
        receipt={"run": "new-control", "update": 0, "indices": [],
                 "counts": counts, "previous_sha256": "0" * 64},
        model_state=parent.state_dict(), optimizer_state=optimizer.state_dict(),
        exposure=counts)

    candidate = worker.ensure_candidate(
        tmp_path / "journal", tmp_path / "candidates", parent=parent,
        schema=None, selection=_selection15(), run="new-control",
        arm="control_entropy_001", plan=tuple(range(16)), update=0,
        should_stop=lambda: False,
        evaluate_fn=lambda model, days, schema, stop: _endpoint15())

    assert candidate["update"] == 0
    assert candidate["checkpoint_generation_sha256"] == first[
        "generation_sha256"]
    assert candidate["selection_tardiness"] == 15.
    assert (tmp_path / "candidates" / "candidate-0000.json").is_file()
    assert worker.ensure_candidate(
        tmp_path / "journal", tmp_path / "candidates", parent=parent,
        schema=None, selection=_selection15(), run="new-control",
        arm="control_entropy_001", plan=tuple(range(16)), update=0,
        should_stop=lambda: False,
        evaluate_fn=lambda *args: (_ for _ in ()).throw(
            AssertionError("sealed candidate must not re-evaluate"))) == candidate


def test_selection_and_gate_cannot_open_before_all_hundred_updates(tmp_path):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    worker = import_module("experiments.ppo_entropy_durable_worker_20261027")
    _initial(journal, tmp_path / "journal")

    with pytest.raises(ValueError, match="100"):
        worker.choose_only_after_full(
            tmp_path / "journal", tmp_path / "candidates",
            run="new-control", plan=tuple(range(16)))


def test_full_chain_selects_only_frozen_candidate_without_gate_access(tmp_path):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    worker = import_module("experiments.ppo_entropy_durable_worker_20261027")
    core = import_module("experiments.ppo_fullpool_longrun_core_20261023")
    folder = tmp_path / "journal"
    candidate_folder = tmp_path / "candidates"
    candidate_folder.mkdir()
    plan = core.schedule(core.SEED)
    previous = _initial(journal, folder)
    milestones = {0: previous["generation_sha256"]}
    counts = Counter()
    for update in range(1, 101):
        indices = plan[(update - 1) * 16:update * 16]
        counts.update(indices)
        exposure = [counts[index] for index in range(300)]
        previous = journal.commit_update(
            folder, update=update,
            previous_sha256=previous["generation_sha256"],
            receipt={"run": "new-control", "update": update,
                     "indices": list(indices), "counts": exposure,
                     "previous_sha256": previous["generation_sha256"]},
            model_state=_weights(),
            optimizer_state={"state": {}, "param_groups": []},
            exposure=exposure)
        if update in core.CHECKPOINT_UPDATES:
            milestones[update] = previous["generation_sha256"]
    for update in core.CHECKPOINT_UPDATES:
        day_tardiness = .5 if update == 20 else 1. + update / 100
        candidate = {
            "update": update,
            "selection_tardiness": 15 * day_tardiness,
            "checkpoint_generation_sha256": milestones[update],
            "endpoint": _endpoint15(day_tardiness)}
        (candidate_folder / f"candidate-{update:04d}.json").write_text(
            json.dumps(candidate), encoding="utf-8")

    choice = worker.choose_only_after_full(
        folder, candidate_folder, run="new-control", plan=plan)

    assert choice["update"] == 20
    assert choice["selection_only"] is True
    assert choice["gate_evaluated"] is False
    assert set(choice["candidate_sha256"]) == {
        str(update) for update in core.CHECKPOINT_UPDATES}


def test_arm_restart_skips_committed_update_and_retries_only_uncommitted(tmp_path):
    worker = import_module("experiments.ppo_entropy_durable_worker_20261027")
    core = import_module("experiments.ppo_fullpool_longrun_core_20261023")
    parent = torch.nn.Sequential(*(torch.nn.Linear(1, 1) for _ in range(33)))
    training = [SimpleNamespace(instance_id=f"train-60-{index:03d}", n_tasks=1)
                for index in range(300)]
    plan = core.schedule(core.SEED)
    calls = []

    def interrupt_at_second(arm_state, days, schema, indices, *, update, seed,
                            should_stop):
        calls.append(update)
        if update == 2:
            raise InterruptedError("simulated process loss before commit")
        return {"update": update, "complete_episodes": 16,
                "transitions": 16,
                "rows": [{"instance_id": days[index].instance_id,
                          "complete": True, "filtered_candidates": 0,
                          "makespan": 1., "total_tardiness": 0.,
                          "actions": [(0, 0)]} for index in indices],
                "optimization": {"optimized_transitions": 16,
                                 "optimization_coverage": 1.,
                                 "full_buffer_diagnostics_complete": 1}}

    for _ in range(2):
        with pytest.raises(InterruptedError, match="before commit"):
            worker.run_training_arm(
                tmp_path, arm="control_entropy_001", parent=parent,
                schema=None, training=training, selection=_selection15(),
                plan=plan, should_stop=lambda: False,
                update_fn=interrupt_at_second,
                evaluate_fn=lambda *args: _endpoint15())

    assert calls == [1, 2, 2]
    assert worker.resume_position(
        tmp_path / "journal", run="ppo_entropy_durable_20261027/control_entropy_001",
        schedule=plan) == 2


def test_gate_is_evaluated_only_after_selection_choice_is_durable(tmp_path, monkeypatch):
    worker = import_module("experiments.ppo_entropy_durable_worker_20261027")
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    parent = torch.nn.Sequential(*(torch.nn.Linear(1, 1) for _ in range(33)))
    selection = _selection15()
    train30 = [SimpleNamespace(instance_id=f"train-{scale}-{index:03d}")
               for scale in (60, 80, 100) for index in range(10)]
    gate = [SimpleNamespace(instance_id=f"validation-{scale}-{index:03d}")
            for scale in (60, 80, 100) for index in range(5, 15)]
    candidates = tmp_path / "candidates"
    candidates.mkdir()
    for update in (0, 20):
        (candidates / f"candidate-{update:04d}.json").write_text(
            json.dumps({"update": update, "selection_tardiness": 15.,
                        "checkpoint_generation_sha256": "a" * 64,
                        "endpoint": _endpoint15()}), encoding="utf-8")
    choice = {"update": 20,
              "candidate_sha256": {str(update): journal._sha(
                  candidates / f"candidate-{update:04d}.json")
                  for update in (0, 20)},
              "selection_only": True, "gate_evaluated": False}
    monkeypatch.setattr(worker.journal, "load_at_update", lambda *args, **kwargs: {
        "state": {"model_state": parent.state_dict()}})
    calls = []

    def evaluate(model, days, schema, stop):
        assert (tmp_path / "selection_choice.json").is_file()
        calls.append(tuple(day.instance_id for day in days))
        rows = []
        for day in days:
            n_tasks = int(day.instance_id.split("-")[1])
            rows.append({"instance_id": day.instance_id, "complete": True,
                         "blocked_candidate_count": 0, "makespan": 700.,
                         "total_tardiness": 1.,
                         "actions": [(0, task) for task in range(n_tasks)]})
        return {"days": rows, "total_tardiness": len(rows) * 1.}

    screen = worker.finish_arm(
        tmp_path, arm="control_entropy_001", parent=parent, schema=None,
        train30=train30, selection=selection, gate=gate,
        plan=tuple(range(16)), choice=choice, should_stop=lambda: False,
        evaluate_fn=evaluate)

    assert len(calls) == 4
    assert (tmp_path / "endpoints.json").is_file()
    assert screen["selected_update"] == 20
