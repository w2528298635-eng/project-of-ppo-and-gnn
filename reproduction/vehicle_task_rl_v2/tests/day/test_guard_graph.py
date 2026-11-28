import numpy as np
import torch

from vehicle_task_rl.algorithms.ppo import RolloutBuffer
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import FeatureSchema, build_state_graph, build_state_graph_template
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from vehicle_task_rl.training.imitation import teacher_examples
from vehicle_task_rl.training.teachers import dispatch_schedule, replay_schedule


def schema():
    return FeatureSchema(('叉车',), ('transport',), {}, {})


def test_top_k_never_changes_allowed_dispatch_actions(day_trap_instance):
    env = VehicleTaskEnv(0, day_horizon_min=720)
    obs = env.reset(day_trap_instance)
    for top_k in (0, 1, 5):
        graph = build_state_graph(day_trap_instance, obs, schema(), top_k, action_time_features=True)
        np.testing.assert_array_equal(graph.action_pairs, env.feasible_actions())
    template = build_state_graph_template(day_trap_instance, schema())
    rebuilt = build_state_graph(day_trap_instance, obs, schema(), 1, action_time_features=True)
    cached = build_state_graph(day_trap_instance, obs, schema(), 1, template=template, action_time_features=True)
    torch.set_num_threads(1)
    model = HeteroActorCritic(rebuilt.vehicle_x.shape[1], rebuilt.task_x.shape[1], hidden_size=16, candidate_feature_size=3)
    with torch.no_grad():
        a, _ = model(rebuilt)
        b, _ = model(cached)
    torch.testing.assert_close(a, b, rtol=0, atol=1e-7)


def test_snapshot_and_teacher_replay_use_identical_numbering(day_trap_instance):
    factory = lambda: VehicleTaskEnv(0, day_horizon_min=720)
    env = factory()
    obs = env.reset(day_trap_instance)
    original = obs.allowed_action_pairs.copy()
    buffer = RolloutBuffer()
    buffer.add(day_trap_instance, obs, tuple(env.feasible_actions()[0]), 0., 0., 0., False)
    env.step(0)
    np.testing.assert_array_equal(buffer.entries[0].observation.allowed_action_pairs, original)
    assert not buffer.entries[0].observation.allowed_action_pairs.flags.writeable
    for rule in ('ect', 'edd', 'min_slack'):
        teacher = dispatch_schedule(day_trap_instance, rule, env_factory=factory)
        assert replay_schedule(day_trap_instance, teacher.action_pairs, rule, env_factory=factory).rank == teacher.rank
        examples = teacher_examples(day_trap_instance, teacher, schema(), top_k=1,
                                    action_time_features=True, env_factory=factory)
        assert [tuple(e.graph.action_pairs[e.action_index]) for e in examples] == list(teacher.action_pairs)
