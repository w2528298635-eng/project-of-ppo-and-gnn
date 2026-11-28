import numpy as np
import torch

from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import FeatureSchema
from vehicle_task_rl.rebuild.v3_graph import V3GraphSchema, build_v3_state_graph
from vehicle_task_rl.rebuild.v3_model import V3ActorCritic


def _schema():
    return V3GraphSchema(FeatureSchema(("叉车",), ("厂内闪送",), {}, {}), (2.0,))


def _late_day():
    vehicle = Vehicle("V1", "叉车", 4.0, "A")
    task = Task("T1", "W1", "厂内闪送", "叉车", 2.0, 0.0, 0.0,
                1.0, 1.0, 800.0, 0.0, 0.0, 50.0, 5.0, "urgent")
    return DailyInstance("late-day", DatasetSplit.TRAIN, (vehicle,), (task,),
                         ((0.0,),), ((0.0,),), 720.0)


def _three_task_day():
    vehicles = (Vehicle("V1", "叉车", 5.0, "A"),
                Vehicle("V2", "叉车", 3.0, "B"))
    tasks = (
        Task("T1", "W1", "厂内闪送", "叉车", 2.0, 0, 0, 1, 1, 5, 10, 5, 25),
        Task("T2", "W2", "厂内闪送", "叉车", 4.0, 0, 0, 2, 2, 5, 20, 5, 40),
        Task("T3", "W3", "厂内闪送", "叉车", 2.0, 0, 0, 3, 3, 5, 5, 5, 20),
    )
    return DailyInstance("three-task", DatasetSplit.TRAIN, vehicles, tasks,
        ((1.0, 10.0, 2.0), (4.0, 1.0, 4.0)),
        ((0.0, 3.0, 7.0), (6.0, 0.0, 2.0), (4.0, 5.0, 0.0)), 60.0)


def _model(day, schema):
    graph = build_v3_state_graph(day, VehicleTaskEnv(balance_lambda=0.0).reset(day), schema)
    return V3ActorCritic(graph.base.vehicle_x.shape[1], graph.base.task_x.shape[1],
                         graph.context.shape[1], hidden_size=16, layers=1)


def test_v32_rollout_scores_complete_days_beyond_720_without_dropping_them():
    from vehicle_task_rl.rebuild.v32_ppo import collect_v32_rollout

    day, schema = _late_day(), _schema()
    model = _model(day, schema)
    entries, metrics = collect_v32_rollout(
        model, (day,), schema, rng=np.random.default_rng(7), device="cpu",
        should_stop=lambda: False)

    assert len(entries) == 1 and entries[0].done
    assert entries[0].graph.base.action_pairs.tolist() == [[0, 0]]
    assert metrics == [{"instance_id": "late-day", "tardiness_min": 750.0,
                        "max_completion_min": 800.0, "within_720": False}]


def test_v32_rollout_can_feed_a_real_ppo_update():
    from vehicle_task_rl.rebuild.v3_micro_ppo import micro_ppo_update
    from vehicle_task_rl.rebuild.v32_ppo import collect_v32_rollout

    day, schema = _three_task_day(), _schema()
    model = _model(day, schema)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    entries, _metrics = collect_v32_rollout(
        model, (day,), schema, rng=np.random.default_rng(11), device="cpu",
        should_stop=lambda: False)
    before = {name: value.clone() for name, value in model.state_dict().items()}

    result = micro_ppo_update(model, optimizer, entries, epochs=1,
        microbatch=2, effective_batch=4, target_kl=1.0,
        rng=np.random.default_rng(12))

    assert result["unique_optimized"] == day.n_tasks
    assert any(not torch.equal(before[name], value)
               for name, value in model.state_dict().items())


def test_v32_metric_summary_reports_tardiness_and_720_rate_separately():
    from vehicle_task_rl.rebuild.v32_ppo import summarize_v32_metrics

    summary = summarize_v32_metrics([
        {"instance_id": "a", "tardiness_min": 100.0,
         "max_completion_min": 700.0, "within_720": True},
        {"instance_id": "b", "tardiness_min": 500.0,
         "max_completion_min": 900.0, "within_720": False},
    ])

    assert summary == {"days": 2, "mean_total_tardiness_min": 300.0,
                       "median_total_tardiness_min": 300.0,
                       "p90_total_tardiness_min": 460.0,
                       "within_720_rate": 0.5}


def test_training_budget_reserves_evaluation_time_without_zeroing_short_runs():
    from experiments.ppo_v32_train_20261113 import training_cutoff_seconds

    assert training_cutoff_seconds(1800.0) == 1530.0
    assert training_cutoff_seconds(14400.0) == 12600.0
