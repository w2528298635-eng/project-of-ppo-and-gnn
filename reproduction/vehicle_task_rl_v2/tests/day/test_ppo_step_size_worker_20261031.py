"""The paired LR worker preserves the complete-day durable PPO contract."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

from experiments import ppo_fullpool_longrun_core_20261023 as core
from tests.day.test_ppo_signal_kernel import fixture
from vehicle_task_rl.models.actor_critic import HeteroActorCritic


def worker():
    return import_module("experiments.ppo_step_size_worker_20261031")


def parent66():
    _, schema, graph = fixture(n=20)
    parent = HeteroActorCritic(
        graph.vehicle_x.shape[1], graph.task_x.shape[1], 8, 2, 3)
    assert len(parent.state_dict()) == 66
    return parent, schema


def journal_seed(folder, module, arm):
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    model = torch.nn.Sequential(*(torch.nn.Linear(1, 1) for _ in range(33)))
    optimizer = torch.optim.Adam(model.parameters(), lr=module.ARM_LR[arm])
    counts = [0] * 300
    run = f"{module.RUN}/{arm}"
    journal.commit_update(
        folder, update=0, previous_sha256="0" * 64,
        receipt={"run": run, "top_k": 5, "learning_rate": module.ARM_LR[arm],
                 "update": 0, "indices": [], "counts": counts,
                 "previous_sha256": "0" * 64},
        model_state=model.state_dict(), optimizer_state=optimizer.state_dict(),
        exposure=counts)
    days = [SimpleNamespace(instance_id=f"train-60-{i:03d}", n_tasks=1)
            for i in range(300)]
    return model, optimizer, run, days


def test_two_independent_arms_have_frozen_lr_and_k5_identity():
    parent, schema = parent66()
    module = worker()
    assert module.RUN == "ppo_step_size_20261031"
    assert module.ARM_LR == {"control_lr3e5": 3e-5, "low_lr1e5": 1e-5}
    for name, lr in module.ARM_LR.items():
        state = module.make_arm(parent, schema, name)
        assert state["top_k"] == state["ppo"].top_k == 5
        assert state["optimizer"].param_groups[0]["lr"] == lr
        assert state["optimizer"].state == {}
        assert state["ppo"].entropy_coefficient == 0
        assert all(torch.equal(a, b) for a, b in
                   zip(parent.parameters(), state["model"].parameters()))
        assert all(a.data_ptr() != b.data_ptr() for a, b in
                   zip(parent.parameters(), state["model"].parameters()))


def test_wrong_arm_learning_rate_rejected_before_sampling():
    module = worker()
    with pytest.raises(ValueError, match="learning rate"):
        module.run_update(
            {"top_k": 5, "learning_rate": 3e-5}, (), None, (), update=1,
            seed=30103001, should_stop=lambda: False, arm="low_lr1e5")


def test_wrong_plan_rejected_before_any_write(tmp_path):
    module = worker()
    assert module.SEED == 30103001
    with pytest.raises(ValueError):
        module.run_training_arm(
            tmp_path, arm="control_lr3e5", parent=None, schema=None,
            training=[None] * 300, selection=[None] * 15,
            plan=core.schedule(core.SEED), should_stop=lambda: False)
    assert list(tmp_path.iterdir()) == []


def test_resume_rejects_committed_wrong_optimizer_learning_rate(tmp_path):
    module = worker()
    journal = import_module("experiments.ppo_entropy_durable_journal_20261027")
    arm = "low_lr1e5"
    parent, schema = parent66()
    wrong = torch.optim.Adam(parent.parameters(), lr=3e-5)
    counts = [0] * 300
    journal.commit_update(
        tmp_path / "journal", update=0, previous_sha256="0" * 64,
        receipt={"run": f"{module.RUN}/{arm}", "top_k": 5,
                 "learning_rate": 3e-5, "update": 0, "indices": [],
                 "counts": counts, "previous_sha256": "0" * 64},
        model_state=parent.state_dict(), optimizer_state=wrong.state_dict(),
        exposure=counts)
    with pytest.raises(ValueError, match="learning rate"):
        module.run_training_arm(
            tmp_path, arm=arm, parent=parent, schema=schema,
            training=[None] * 300, selection=[None] * 15,
            plan=core.schedule(module.SEED), should_stop=lambda: False)


@pytest.mark.parametrize("arm,lr", [("control_lr3e5", 3e-5),
                                    ("low_lr1e5", 1e-5)])
def test_committed_full_update_binds_lr_and_refuses_replay(tmp_path, arm, lr):
    module = worker()
    model, optimizer, run, days = journal_seed(tmp_path, module, arm)
    plan = tuple(range(16))
    observed = []

    def completed(arm_state, training, schema, indices, *, update, seed,
                  should_stop, arm):
        observed.append((arm_state["learning_rate"], arm, seed, tuple(indices)))
        return {"update": update, "complete_episodes": 16,
                "transitions": 16,
                "rows": [{"instance_id": training[index].instance_id,
                          "complete": True, "filtered_candidates": 0,
                          "makespan": 700., "total_tardiness": 0.,
                          "actions": [(0, 0)]} for index in indices],
                "optimization": {"optimized_transitions": 16,
                                 "optimization_coverage": 1.,
                                 "full_buffer_diagnostics_complete": 1}}

    state = {"model": model, "optimizer": optimizer, "top_k": 5,
             "learning_rate": lr}
    committed = module.commit_training_update(
        tmp_path, state, run=run, plan=plan, update=1,
        training=days, schema=None, should_stop=lambda: False,
        arm=arm, update_fn=completed)
    assert observed == [(lr, arm, module.SEED, plan)]
    assert committed["receipt"]["learning_rate"] == lr
    assert committed["exposure"][:16] == [1] * 16
    assert module.resume_position(tmp_path, run=run, schedule=plan) == 2
    with pytest.raises(ValueError, match="repeat or skip"):
        module.commit_training_update(
            tmp_path, state, run=run, plan=plan, update=1,
            training=days, schema=None, should_stop=lambda: False,
            arm=arm, update_fn=completed)
    assert observed == [(lr, arm, module.SEED, plan)]


def test_over_720_update_never_advances_pointer(tmp_path):
    module = worker()
    arm = "low_lr1e5"
    model, optimizer, run, days = journal_seed(tmp_path, module, arm)

    def over_limit(arm_state, training, schema, indices, *, update, seed,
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
            tmp_path, {"model": model, "optimizer": optimizer,
                       "top_k": 5, "learning_rate": 1e-5},
            run=run, plan=tuple(range(16)), update=1,
            training=days, schema=None, should_stop=lambda: False,
            arm=arm, update_fn=over_limit)
    assert module.resume_position(
        tmp_path, run=run, schedule=tuple(range(16))) == 1


def test_unselected_gate_cannot_be_opened(tmp_path):
    module = worker()
    with pytest.raises(ValueError, match="selection"):
        module.finish_arm(
            tmp_path, arm="low_lr1e5", parent=None, schema=None,
            train30=(), selection=(), gate=(), plan=(),
            choice={"selection_only": False, "update": 40},
            should_stop=lambda: False)
    assert list(tmp_path.iterdir()) == []

