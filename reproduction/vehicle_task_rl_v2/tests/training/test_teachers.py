from dataclasses import replace

import pytest
import torch

from tests.env.test_scheduling import make_instance
from tests.graph.test_state_graph import schema
from vehicle_task_rl.graph.state_graph import build_state_graph
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from vehicle_task_rl.training.teachers import (
    build_teacher_pool, dispatch_schedule, replay_schedule, update_teacher,
    TeacherSchedule,
)
from vehicle_task_rl.training.imitation import teacher_examples, train_imitation_epoch


def due_sensitive_instance():
    original = make_instance()
    tasks = (
        replace(original.tasks[0], load_min=1, loaded_travel_min=8, unload_min=1, due_min=100),
        replace(original.tasks[1], minimum_tonnage=2, load_min=1, loaded_travel_min=18, unload_min=1, due_min=25),
    )
    return replace(original, vehicles=original.vehicles[:1], tasks=tasks,
                   initial_empty_min=((0, 0),), successor_empty_min=((0, 0), (0, 0)), h_ref=100)


def test_deadline_teacher_beats_ect_on_hand_checked_instance():
    instance = due_sensitive_instance()
    ect = dispatch_schedule(instance, "ect")
    edd = dispatch_schedule(instance, "edd")
    slack = dispatch_schedule(instance, "min_slack")
    assert ect.action_pairs == ((0, 0), (0, 1))
    assert ect.total_tardiness == pytest.approx(5)
    assert edd.action_pairs == ((0, 1), (0, 0))
    assert edd.total_tardiness == 0
    assert slack.total_tardiness == 0
    pool = build_teacher_pool([instance])
    assert pool[instance.instance_id].total_tardiness == 0


def test_min_slack_chooses_earliest_vehicle_for_selected_order():
    instance = make_instance()
    instance = replace(instance, tasks=(instance.tasks[0], replace(instance.tasks[1], due_min=100), instance.tasks[2]))
    schedule = dispatch_schedule(instance, "min_slack")
    assert schedule.action_pairs[0] == (0, 2)  # 17 vs V2 finish 19
    assert (1, 1) not in schedule.action_pairs  # 3T cannot carry 4T


def test_teacher_refresh_keeps_better_incumbent_and_roundtrips():
    instance = due_sensitive_instance()
    good = dispatch_schedule(instance, "edd")
    poor = dispatch_schedule(instance, "ect")
    assert update_teacher(good, poor) is good
    assert update_teacher(poor, good) is good
    restored = TeacherSchedule.from_dict(good.to_dict())
    assert restored == good
    assert replay_schedule(instance, restored.action_pairs).total_tardiness == 0
    with pytest.raises(ValueError, match="once"):
        replay_schedule(instance, ((0, 0), (0, 0)))


def test_imitation_updates_real_actor_towards_teacher():
    torch.set_num_threads(1)
    torch.manual_seed(123)
    instance = due_sensitive_instance()
    teacher = dispatch_schedule(instance, "edd")
    examples = teacher_examples(instance, teacher, schema(), top_k=2, action_time_features=True)
    model = HeteroActorCritic(examples[0].graph.vehicle_x.shape[1],
                             examples[0].graph.task_x.shape[1], hidden_size=16,
                             candidate_feature_size=3)
    graph = examples[0].graph
    before = torch.softmax(model(graph)[0], dim=0)[examples[0].action_index].item()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(20):
        stats = train_imitation_epoch(model, optimizer, examples, minibatch_size=2)
    after = torch.softmax(model(graph)[0], dim=0)[examples[0].action_index].item()
    assert after > before + 0.15
    assert stats["imitation_loss"] < 0.5
