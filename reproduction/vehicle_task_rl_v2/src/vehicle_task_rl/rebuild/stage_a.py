"""Full-day reference scoring and descriptive difficulty features."""

from collections import Counter, defaultdict
import hashlib
import math

import numpy as np

from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.training.teachers import dispatch_schedule, pair_action_index


def evaluate_rule(instance, rule: str) -> dict:
    """Score every task even when the completed reference day exceeds 720."""
    schedule = dispatch_schedule(instance, rule,
                                 env_factory=lambda: VehicleTaskEnv(balance_lambda=0))
    env = VehicleTaskEnv(balance_lambda=0)
    env.reset(instance)
    for pair in schedule.action_pairs:
        env.step(pair_action_index(env, pair))
    metrics = compute_metrics(env)
    if not math.isclose(metrics.total_tardiness, schedule.total_tardiness,
                        rel_tol=0, abs_tol=1e-7):
        raise ValueError("reference replay changed full-day tardiness")
    return {"instance_id": instance.instance_id, "rule": rule,
            "completed": True, "within_720": metrics.makespan <= 720,
            "total_tardiness_min": metrics.total_tardiness,
            "makespan_min": metrics.makespan,
            "on_time_rate": metrics.on_time_rate}


def evaluate_greedy(instance, predict_logits) -> dict:
    """Complete a pure greedy day without certificate filtering or search."""
    env = VehicleTaskEnv(balance_lambda=0, reward_scale_min=720)
    observation = env.reset(instance)
    pairs = []
    reward_sum = 0.0
    for _ in range(instance.n_tasks):
        actions = env.feasible_actions()
        scores = np.asarray(predict_logits(instance, observation, actions), dtype=np.float64)
        if scores.shape != (len(actions),) or not np.isfinite(scores).all():
            raise ValueError("greedy logits must be finite and match all legal actions")
        chosen = int(np.argmax(scores))
        pairs.append([int(value) for value in actions[chosen]])
        observation, reward, _done, _info = env.step(chosen)
        reward_sum += reward
    metrics = compute_metrics(env)
    if not math.isclose(-reward_sum * 720, metrics.total_tardiness,
                        rel_tol=0, abs_tol=1e-7):
        raise ValueError("full-day reward and tardiness differ")
    return {"instance_id": instance.instance_id, "completed": True,
            "within_720": metrics.makespan <= 720,
            "total_tardiness_min": metrics.total_tardiness,
            "makespan_min": metrics.makespan,
            "on_time_rate": metrics.on_time_rate,
            "reward_sum": reward_sum, "action_pairs": pairs}


def compare_total_tardiness(model_rows: list[dict], baseline_rows: list[dict]) -> dict:
    """Use the sum of complete daily costs; keep feasibility separate."""
    def keyed(rows):
        result = {}
        for row in rows:
            identity = row["instance_id"]
            if identity in result:
                raise ValueError("duplicate day in comparison")
            if row["completed"] is not True:
                raise ValueError("comparison requires complete days")
            cost = row["total_tardiness_min"]
            if not math.isfinite(cost) or cost < 0 or type(row["within_720"]) is not bool:
                raise ValueError("invalid full-day score or feasibility")
            result[identity] = row
        return result

    model = keyed(model_rows)
    baseline = keyed(baseline_rows)
    if not model or model.keys() != baseline.keys():
        raise ValueError("comparison requires identical nonempty days")
    base_total = math.fsum(row["total_tardiness_min"] for row in baseline.values())
    if base_total <= 0:
        raise ValueError("baseline total tardiness must be positive")
    model_total = math.fsum(row["total_tardiness_min"] for row in model.values())
    return {"instance_count": len(model), "model_total_tardiness_min": model_total,
            "baseline_total_tardiness_min": base_total,
            "improvement_fraction": (base_total - model_total) / base_total,
            "model_feasible_days": sum(row["within_720"] for row in model.values()),
            "baseline_feasible_days": sum(row["within_720"] for row in baseline.values()),
            "common_feasible_days": sum(model[key]["within_720"] and
                                        baseline[key]["within_720"] for key in model)}


def profile_day(instance) -> dict:
    """Report demand and time pressure without implying they prove feasibility."""
    counts = Counter(vehicle.category for vehicle in instance.vehicles)
    loads = defaultdict(float)
    compatible_counts = []
    for task in instance.tasks:
        loads[task.required_category] += task.processing_min
        compatible_counts.append(sum(vehicle.category == task.required_category and
                                     vehicle.tonnage >= task.minimum_tonnage
                                     for vehicle in instance.vehicles))
    if not compatible_counts or min(compatible_counts) <= 0:
        raise ValueError("day has an unserviceable task")
    bounds = []
    for category in sorted({task.required_category for task in instance.tasks}):
        thresholds = sorted({task.minimum_tonnage for task in instance.tasks
                             if task.required_category == category})
        for threshold in thresholds:
            tasks = [task for task in instance.tasks
                     if task.required_category == category
                     and task.minimum_tonnage >= threshold]
            vehicles = [vehicle for vehicle in instance.vehicles
                        if vehicle.category == category and vehicle.tonnage >= threshold]
            if not vehicles:
                raise ValueError("day has an unserviceable specification")
            bounds.append({"category": category, "minimum_tonnage": threshold,
                           "task_count": len(tasks),
                           "compatible_vehicle_count": len(vehicles),
                           "processing_load_lower_bound_min":
                               math.fsum(task.processing_min for task in tasks) / len(vehicles)})
    cutoffs = (180, 360, 540, 720)
    reference = evaluate_rule(instance, "ect")
    return {"instance_id": instance.instance_id, "task_count": instance.n_tasks,
            "vehicle_count_by_category": dict(sorted(counts.items())),
            "service_load_min_by_category": dict(sorted(loads.items())),
            "due_prefix_task_counts": {str(c): sum(t.due_min <= c for t in instance.tasks)
                                       for c in cutoffs},
            "due_prefix_service_minutes": {
                str(c): float(math.fsum(t.processing_min for t in instance.tasks if t.due_min <= c))
                for c in cutoffs},
            "unique_compatible_vehicle_fraction":
                sum(n == 1 for n in compatible_counts) / len(compatible_counts),
            "minimum_compatible_vehicle_count": min(compatible_counts),
            "specification_load_lower_bounds": bounds,
            "maximum_specification_load_lower_bound_min": max(
                bound["processing_load_lower_bound_min"] for bound in bounds),
            "ect_tardiness_min": reference["total_tardiness_min"],
            "ect_makespan_min": reference["makespan_min"],
            "ect_day_feasible": reference["within_720"],
            "ect_zero_tardiness": reference["total_tardiness_min"] == 0}


def cohort_profile(days) -> dict:
    days = list(days)
    if not days or any(day.split.value not in {"train", "validation"} for day in days):
        raise ValueError("cohort requires nonempty TRAIN/VAL days only")
    if len({day.instance_id for day in days}) != len(days):
        raise ValueError("duplicate instance in cohort")
    profiles = [profile_day(day) for day in days]
    cutoffs = ("180", "360", "540", "720")
    n = len(days)
    return {"day_count": n,
            "split_counts": dict(sorted(Counter(day.split.value for day in days).items())),
            "scale_counts": dict(sorted(Counter(str(day.n_tasks) for day in days).items())),
            "ect_feasible_fraction": sum(p["ect_day_feasible"] for p in profiles) / n,
            "ect_zero_tardiness_fraction": sum(p["ect_zero_tardiness"] for p in profiles) / n,
            "mean_ect_tardiness_min": math.fsum(p["ect_tardiness_min"] for p in profiles) / n,
            "mean_ect_makespan_min": math.fsum(p["ect_makespan_min"] for p in profiles) / n,
            "mean_maximum_specification_load_lower_bound_min": math.fsum(
                p["maximum_specification_load_lower_bound_min"] for p in profiles) / n,
            "maximum_specification_load_lower_bound_min": max(
                p["maximum_specification_load_lower_bound_min"] for p in profiles),
            "mean_unique_compatible_vehicle_fraction": math.fsum(
                p["unique_compatible_vehicle_fraction"] for p in profiles) / n,
            "mean_due_prefix_task_fraction": {
                c: math.fsum(p["due_prefix_task_counts"][c] / p["task_count"]
                               for p in profiles) / n for c in cutoffs},
            "mean_due_prefix_service_minutes": {
                c: math.fsum(p["due_prefix_service_minutes"][c] for p in profiles) / n
                for c in cutoffs},
            "days": profiles}


def select_pilot(days, *, seed: int, count_per_scale: dict[int, int]):
    days = list(days)
    if type(seed) is not int or not count_per_scale or any(
            type(n) is not int or type(target) is not int or target <= 0
            for n, target in count_per_scale.items()):
        raise ValueError("invalid pilot selection contract")
    if len({day.instance_id for day in days}) != len(days):
        raise ValueError("duplicate eligible day identity")
    selected = []
    for scale, target in sorted(count_per_scale.items()):
        eligible = [day for day in days if day.split.value == "train" and day.n_tasks == scale]
        if len(eligible) < target:
            raise ValueError("insufficient sealed TRAIN days for pilot")
        eligible.sort(key=lambda day: (
            hashlib.sha256(f"{seed}:{day.instance_id}".encode("utf-8")).hexdigest(),
            day.instance_id))
        selected.extend(eligible[:target])
    return selected
