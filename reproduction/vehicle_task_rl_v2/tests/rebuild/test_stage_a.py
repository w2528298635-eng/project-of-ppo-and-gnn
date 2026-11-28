"""Stage A contracts for full-day scoring and difficulty profiling."""

import pytest

from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.rebuild.stage_a import (
    cohort_profile, compare_total_tardiness, evaluate_greedy, evaluate_rule, profile_day,
    select_pilot,
)


def long_day():
    vehicle = Vehicle("v", "truck", 2.0, "p")
    tasks = tuple(
        Task(str(i), str(i), "haul", "truck", 1.0, 0, 0, 0, 0,
             200, 0, 200, 100)
        for i in range(2)
    )
    return DailyInstance("long", DatasetSplit.TRAIN, (vehicle,), tasks,
                         ((0.0, 0.0),), ((0.0, 0.0), (0.0, 0.0)), 800.0)


def test_ect_keeps_full_tardiness_when_day_exceeds_720():
    result = evaluate_rule(long_day(), "ect")
    assert result["completed"] is True
    assert result["makespan_min"] == 800.0
    assert result["total_tardiness_min"] == 1000.0
    assert result["within_720"] is False


def test_greedy_evaluation_keeps_full_reward_and_reports_boundary_separately():
    def first_action(_instance, _observation, actions):
        return [1.0] + [0.0] * (len(actions) - 1)

    result = evaluate_greedy(long_day(), first_action)
    assert result["completed"] is True
    assert result["action_pairs"] == [[0, 0], [0, 1]]
    assert result["makespan_min"] == 800.0
    assert result["within_720"] is False
    assert result["total_tardiness_min"] == 1000.0
    assert result["reward_sum"] == pytest.approx(-1000 / 720)


def test_greedy_evaluation_rejects_nonfinite_logits():
    with pytest.raises(ValueError, match="logits"):
        evaluate_greedy(long_day(), lambda *_: [float("nan"), 0.0])


def test_comparison_rejects_partial_model_or_partial_baseline():
    full_model = {"instance_id": "a", "completed": True, "within_720": True,
                  "total_tardiness_min": 90.0}
    full_ect = {"instance_id": "a", "completed": True, "within_720": False,
                "total_tardiness_min": 100.0}
    assert compare_total_tardiness([full_model], [full_ect])["improvement_fraction"] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="complete"):
        compare_total_tardiness([{**full_model, "completed": False}], [full_ect])
    with pytest.raises(ValueError, match="complete"):
        compare_total_tardiness([full_model], [{**full_ect, "completed": False}])


def test_comparison_uses_total_cost_and_requires_positive_baseline():
    model = [
        {"instance_id": "a", "completed": True, "within_720": True, "total_tardiness_min": 40.0},
        {"instance_id": "b", "completed": True, "within_720": True, "total_tardiness_min": 1.0},
    ]
    ect = [
        {"instance_id": "a", "completed": True, "within_720": True, "total_tardiness_min": 100.0},
        {"instance_id": "b", "completed": True, "within_720": True, "total_tardiness_min": 1.0},
    ]
    assert compare_total_tardiness(model, ect)["improvement_fraction"] == pytest.approx(60 / 101)
    with pytest.raises(ValueError, match="positive"):
        compare_total_tardiness(model, [{**row, "total_tardiness_min": 0.0} for row in ect])


def test_profile_exposes_load_due_pressure_and_scarce_resources():
    result = profile_day(long_day())
    assert result["task_count"] == 2
    assert result["vehicle_count_by_category"] == {"truck": 1}
    assert result["service_load_min_by_category"] == {"truck": 800.0}
    assert result["due_prefix_task_counts"]["180"] == 2
    assert result["due_prefix_service_minutes"]["180"] == 800.0
    assert result["unique_compatible_vehicle_fraction"] == 1.0
    assert result["maximum_specification_load_lower_bound_min"] == 800.0
    assert result["specification_load_lower_bounds"] == [
        {"category": "truck", "minimum_tonnage": 1.0,
         "task_count": 2, "compatible_vehicle_count": 1,
         "processing_load_lower_bound_min": 800.0}]
    assert result["ect_day_feasible"] is False
    assert result["ect_tardiness_min"] == 1000.0


def test_cohort_profile_rejects_test_days_and_deduplicates_train_days():
    day = long_day()
    with pytest.raises(ValueError, match="TRAIN"):
        cohort_profile([day, __import__("dataclasses").replace(day, split=DatasetSplit.TEST)])
    with pytest.raises(ValueError, match="duplicate"):
        cohort_profile([day, day])


def test_cohort_profile_aggregates_complete_day_metrics():
    from dataclasses import replace

    days = [long_day(), replace(long_day(), instance_id="second")]
    result = cohort_profile(days)
    assert result["day_count"] == 2
    assert result["scale_counts"] == {"2": 2}
    assert result["ect_feasible_fraction"] == 0.0
    assert result["ect_zero_tardiness_fraction"] == 0.0
    assert result["mean_ect_tardiness_min"] == 1000.0
    assert result["mean_due_prefix_task_fraction"]["180"] == 1.0


def test_pilot_selection_is_reproducible_train_only_and_no_replacement():
    from dataclasses import replace

    days = [replace(long_day(), instance_id=f"train-{i}") for i in range(4)]
    days.append(replace(long_day(), instance_id="used-val", split=DatasetSplit.VALIDATION))
    selected = select_pilot(days, seed=20261108, count_per_scale={2: 2})
    reversed_input = select_pilot(list(reversed(days)), seed=20261108, count_per_scale={2: 2})
    assert [day.instance_id for day in selected] == [day.instance_id for day in reversed_input]
    assert len(selected) == 2
    assert all(day.split == DatasetSplit.TRAIN for day in selected)
    assert len({day.instance_id for day in selected}) == 2
    with pytest.raises(ValueError, match="insufficient"):
        select_pilot(days, seed=20261108, count_per_scale={2: 5})
