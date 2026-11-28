from __future__ import annotations

import pandas as pd
import torch

from tests.env.test_scheduling import make_instance
from tests.graph.test_state_graph import schema
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.evaluation import evaluate_policy, summarize_metrics
from vehicle_task_rl.graph.state_graph import build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic


def test_deterministic_evaluation_repeats_and_summary_uses_instance_rows() -> None:
    instance = make_instance()
    feature_schema = schema()
    env = VehicleTaskEnv()
    observation = env.reset(instance)
    graph = build_state_graph(instance, observation, feature_schema, top_k=2)
    model = HeteroActorCritic(
        graph.vehicle_x.shape[1], graph.task_x.shape[1], hidden_size=16
    )

    first = evaluate_policy(
        model, [instance], feature_schema, top_k=2, device="cpu", deterministic=True
    )
    second = evaluate_policy(
        model, [instance], feature_schema, top_k=2, device="cpu", deterministic=True
    )
    metric_columns = [
        "total_tardiness",
        "average_tardiness",
        "maximum_tardiness",
        "on_time_rate",
        "tardy_task_count",
        "makespan",
        "total_empty_travel",
        "final_imbalance",
        "episode_objective",
    ]
    pd.testing.assert_frame_equal(first[metric_columns], second[metric_columns])
    assert len(first) == 1

    summary = summarize_metrics(pd.concat([first, second], ignore_index=True))
    assert summary.loc[0, "policy"] == "ppo_deterministic"
    assert summary.loc[0, "instance_count"] == 2
    assert summary.loc[0, "total_tardiness_mean"] == first.loc[0, "total_tardiness"]
    assert "total_tardiness_std" in summary.columns


def test_evaluation_objective_uses_requested_scale_and_balance():
    import pytest
    from vehicle_task_rl.evaluation import evaluate_ect
    frame = evaluate_ect([make_instance()], reward_scale_min=1000.0, balance_lambda=0.1)
    assert frame.loc[0, "total_tardiness"] == pytest.approx(12.0)
    assert frame.loc[0, "episode_objective"] == pytest.approx(-0.017444444444444443)
