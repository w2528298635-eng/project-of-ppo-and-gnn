"""V3 representation must retain all legal actions and global resource demand."""

from dataclasses import replace

import numpy as np
import torch

from tests.env.test_scheduling import make_instance
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import FeatureSchema
from vehicle_task_rl.rebuild.v3_graph import V3GraphSchema, build_v3_state_graph


def schema():
    return V3GraphSchema(FeatureSchema(("叉车",), ("厂内闪送",), {}, {}),
                         tonnage_levels=(1.0, 2.0))


def test_v3_graph_preserves_complete_joint_action_support_and_full_successors():
    day = make_instance()
    env = VehicleTaskEnv(balance_lambda=0)
    graph = build_v3_state_graph(day, env.reset(day), schema())
    np.testing.assert_array_equal(graph.base.action_pairs, env.feasible_actions())
    assert graph.base.successor_index.shape[1] == 6
    assert graph.base.candidate_attr.shape[1] == 6
    assert graph.base.successor_attr.shape[1] == 5
    assert torch.isfinite(graph.context).all()


def test_v3_context_distinguishes_doubled_demand_with_same_average_task_features():
    from tests.rebuild.test_v3_pilot import fixture_protocol, fixture_source
    from vehicle_task_rl.rebuild.v3_pilot import make_candidate

    source = fixture_source()
    small, _ = make_candidate(source, fixture_protocol(), instance_id="v3-context-small",
                              task_count=2, scenario="regular")
    large, _ = make_candidate(source, fixture_protocol(), instance_id="v3-context-large",
                              task_count=4, scenario="regular")
    feature = V3GraphSchema(FeatureSchema(("truck",), ("work",), {}, {}), (1.0,))
    a = build_v3_state_graph(small, VehicleTaskEnv().reset(small), feature)
    b = build_v3_state_graph(large, VehicleTaskEnv().reset(large), feature)
    assert a.context[0, 0] == 0.02
    assert b.context[0, 0] == 0.04
    assert not torch.equal(a.context, b.context)


def test_v3_graph_cannot_read_a_completed_tasks_due_date():
    day = make_instance()
    env = VehicleTaskEnv(balance_lambda=0)
    env.reset(day)
    env.step(0)
    observation = env.observation()
    graph = build_v3_state_graph(day, observation, schema())
    completed = next(i for i, keep in enumerate(observation.remaining_mask) if not keep)
    tasks = list(day.tasks)
    tasks[completed] = replace(tasks[completed], due_min=9999.0)
    altered = build_v3_state_graph(replace(day, tasks=tuple(tasks)), observation, schema())
    assert torch.equal(graph.context, altered.context)
    assert torch.equal(graph.base.candidate_attr, altered.base.candidate_attr)
    assert torch.equal(graph.base.successor_attr, altered.base.successor_attr)
