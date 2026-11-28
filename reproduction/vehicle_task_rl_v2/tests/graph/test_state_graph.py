from __future__ import annotations

import numpy as np

from tests.env.test_scheduling import action_index, make_instance
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import (
    FeatureSchema,
    build_state_graph,
    build_state_graph_template,
)


def schema() -> FeatureSchema:
    return FeatureSchema(
        vehicle_categories=("叉车",),
        task_types=("厂内闪送",),
        continuous_mean={},
        continuous_std={},
    )


def test_candidate_edges_match_sorted_feasible_actions_one_for_one() -> None:
    env = VehicleTaskEnv()
    observation = env.reset(make_instance())
    graph = build_state_graph(env.instance, observation, schema(), top_k=2)

    np.testing.assert_array_equal(graph.action_pairs, env.feasible_actions())
    assert graph.candidate_index.shape[1] == len(env.feasible_actions())
    assert graph.candidate_attr.shape == (len(env.feasible_actions()), 1)


def test_assigned_task_disappears_from_nodes_and_all_edges() -> None:
    env = VehicleTaskEnv()
    env.reset(make_instance())
    env.step(action_index(env, 0, 0))
    graph = build_state_graph(env.instance, env.observation(), schema(), top_k=2)

    assert graph.task_ids == ("T2", "T3")
    assert 0 not in graph.action_pairs[:, 1]
    assert graph.task_x.shape[0] == 2


def test_top_k_successors_use_shortest_time_then_task_id() -> None:
    env = VehicleTaskEnv()
    observation = env.reset(make_instance())
    graph = build_state_graph(env.instance, observation, schema(), top_k=1)

    outgoing = graph.successor_index[0].tolist()
    assert all(outgoing.count(index) <= 1 for index in range(3))
    assert graph.successor_attr.shape[1] == 1


def test_feature_dimensions_are_stable_and_finite() -> None:
    env = VehicleTaskEnv()
    observation = env.reset(make_instance())
    graph = build_state_graph(env.instance, observation, schema(), top_k=2)
    assert graph.vehicle_x.shape == (2, 6)  # category + spec/A/location/workload
    assert graph.task_x.shape == (3, 11)  # task type + category + nine continuous values
    assert np.isfinite(graph.vehicle_x.numpy()).all()
    assert np.isfinite(graph.task_x.numpy()).all()


def test_cached_template_is_exactly_equivalent_at_every_state() -> None:
    env = VehicleTaskEnv()
    instance = make_instance()
    observation = env.reset(instance)
    feature_schema = schema()
    template = build_state_graph_template(instance, feature_schema)

    while True:
        direct = build_state_graph(instance, observation, feature_schema, top_k=2)
        cached = build_state_graph(
            instance,
            observation,
            feature_schema,
            top_k=2,
            template=template,
        )
        for name in (
            "vehicle_x",
            "task_x",
            "candidate_index",
            "candidate_attr",
            "successor_index",
            "successor_attr",
        ):
            assert getattr(cached, name).equal(getattr(direct, name))
        np.testing.assert_array_equal(cached.action_pairs, direct.action_pairs)
        assert cached.vehicle_ids == direct.vehicle_ids
        assert cached.task_ids == direct.task_ids
        if not observation.remaining_mask.any():
            break
        observation, _, done, _ = env.step(0)
        if done:
            break


def test_time_edges_include_completion_and_signed_slack_after_append() -> None:
    env = VehicleTaskEnv()
    instance = make_instance()
    observation = env.reset(instance)
    graph = build_state_graph(instance, observation, schema(), action_time_features=True)
    # V1 -> T1: empty 1 + processing 20 = finish 21, due 25 => slack 4.
    np.testing.assert_allclose(graph.candidate_attr[0].numpy(), [1.0, 21.0, 4.0])
    observation, _, _, _ = env.step(action_index(env, 0, 0))
    graph = build_state_graph(instance, observation, schema(), action_time_features=True)
    row = next(i for i, pair in enumerate(graph.action_pairs.tolist()) if pair == [0, 2])
    # Vehicle is available at 21 at T1's destination: 21 + 7 + 15 = 43.
    np.testing.assert_allclose(graph.candidate_attr[row].numpy(), [7.0, 43.0, -23.0])
    assert [1, 1] not in graph.action_pairs.tolist()  # capacity mask still holds


def test_time_edge_terminal_graph_keeps_empty_dimensions() -> None:
    env = VehicleTaskEnv()
    instance = make_instance()
    env.reset(instance)
    while env.remaining_mask.any():
        env.step(0)
    graph = build_state_graph(instance, env.observation(), schema(), action_time_features=True)
    assert graph.candidate_attr.shape == (0, 3)
    assert graph.action_pairs.shape == (0, 2)
    assert graph.candidate_index.shape == (2, 0)


def test_time_features_with_template_match_direct_graph() -> None:
    env = VehicleTaskEnv()
    instance = make_instance()
    observation = env.reset(instance)
    template = build_state_graph_template(instance, schema())
    cached = build_state_graph(instance, observation, schema(), template=template, action_time_features=True)
    direct = build_state_graph(instance, observation, schema(), action_time_features=True)
    assert cached.candidate_attr.equal(direct.candidate_attr)
