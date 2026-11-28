import random
from dataclasses import replace

import pytest

from tests.env.test_scheduling import make_instance
from tests.graph.test_state_graph import schema
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.training.day_imitation import BCCursor, iter_teacher_batches
from vehicle_task_rl.training.teachers import dispatch_schedule


def fixture():
    instances = [replace(make_instance(), instance_id=f'train-{i}') for i in range(3)]
    teachers = {i.instance_id: dispatch_schedule(i, 'edd', env_factory=lambda: VehicleTaskEnv(0, day_horizon_min=720))
                for i in instances}
    cursor = BCCursor(0, (2, 0, 1), 0, 0, random.Random(1).getstate())
    return instances, teachers, cursor


def signature(batch):
    return [(tuple(map(tuple, ex.graph.action_pairs)), ex.action_index,
             tuple(ex.graph.task_x.flatten().tolist())) for ex in batch]


def test_bc_resume_continues_next_example():
    instances, teachers, cursor = fixture()
    options = dict(minibatch_size=2, top_k=2)
    all_batches = list(iter_teacher_batches(instances, teachers, schema(), cursor, **options))
    assert sum(len(batch) for batch, _ in all_batches) == sum(i.n_tasks for i in instances)
    assert all(len(batch) <= 2 for batch, _ in all_batches)
    assert all_batches[-1][1].epoch == 1
    first, saved = all_batches[0]
    assert saved.epoch == 0
    resumed = list(iter_teacher_batches(instances, teachers, schema(), saved, **options))
    assert [signature(b) for b, _ in resumed] == [signature(b) for b, _ in all_batches[1:]]
    assert resumed[-1][1] == all_batches[-1][1]


def test_bc_invalid_cursor_or_batch_refused():
    instances, teachers, cursor = fixture()
    with pytest.raises(ValueError):
        list(iter_teacher_batches(instances, teachers, schema(), replace(cursor, day_order=(0, 0, 1)), minibatch_size=2, top_k=2))
    with pytest.raises(ValueError):
        list(iter_teacher_batches(instances, teachers, schema(), cursor, minibatch_size=64, top_k=2))


def test_bc_checks_budget_between_individual_graphs():
    instances, teachers, cursor = fixture()
    calls = []
    def stop():
        calls.append(1)
        return len(calls) >= 2
    with pytest.raises(RuntimeError, match='budget'):
        list(iter_teacher_batches(instances, teachers, schema(), cursor,
                                  minibatch_size=2, top_k=2, should_stop=stop))


def test_bc_expiry_after_forward_prevents_optimizer_step():
    import torch
    from vehicle_task_rl.models.actor_critic import HeteroActorCritic
    from vehicle_task_rl.training.day_imitation import train_day_imitation_batch
    instances, teachers, cursor = fixture()
    batch, _ = next(iter_teacher_batches(instances, teachers, schema(), cursor, minibatch_size=2, top_k=2))
    graph = batch[0].graph
    model = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], hidden_size=16, candidate_feature_size=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    before = [p.detach().clone() for p in model.parameters()]
    calls = []
    def stop():
        calls.append(1)
        return len(calls) >= 2
    with pytest.raises(RuntimeError, match='budget'):
        train_day_imitation_batch(model, optimizer, batch, max_grad_norm=.5, should_stop=stop)
    assert not optimizer.state
    for a, b in zip(before, model.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
