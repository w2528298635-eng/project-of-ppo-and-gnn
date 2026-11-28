"""Model-blind V3 synthetic scenario pilot from sealed TRAIN templates."""

from collections import Counter
from dataclasses import replace
import hashlib
import json
import math

from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task
from vehicle_task_rl.rebuild.stage_a import evaluate_rule
from vehicle_task_rl.synthetic.day_sampling import sample_orders
from vehicle_task_rl.synthetic.generation import handling_minutes, rng_for, select_fleet
from vehicle_task_rl.synthetic.templates import stable_hash
from vehicle_task_rl.training.teachers import dispatch_schedule


def _category_seed(seed, *parts):
    return int(stable_hash((seed, *parts))[:16], 16)


def _tier(seed, instance_id, subtype, mix):
    rng = rng_for(seed, instance_id, "tier", subtype)
    draw = rng.random()
    cursor = 0.0
    for name in ("urgent", "normal", "relaxed"):
        cursor += float(mix.get(name, 0))
        if draw < cursor:
            return name
    if not math.isclose(cursor, 1.0, abs_tol=1e-12):
        raise ValueError("urgency mix must sum to one")
    return "relaxed"


def make_candidate(source, protocol: dict, *, instance_id: str,
                   task_count: int, scenario: str):
    """Sample an independent complete day; every travel time carries provenance."""
    if not instance_id.startswith("v3-") or task_count <= 0:
        raise ValueError("invalid V3 versioned identity or size")
    settings = protocol["scenarios"][scenario]
    seed = protocol["seed"]
    sampled = sample_orders(source.templates, source.category_weights, task_count,
        _category_seed(seed, instance_id, "orders"),
        batch_fraction=protocol["business_sampling"]["batch_fraction"],
        batch_size_range=tuple(protocol["business_sampling"]["batch_size_range"]))
    fleet = select_fleet(source.vehicles,
        tuple((template.required_category, template.minimum_tonnage)
              for template in sampled.templates), settings["fleet_count"],
        _category_seed(seed, instance_id, "fleet"))
    loaded_modes, initial_modes, successor_modes = Counter(), Counter(), Counter()
    tasks = []
    for index, template in enumerate(sampled.templates):
        task_id = f"{instance_id}-order-{index:04d}"
        load, unload = handling_minutes(seed, instance_id, task_id,
            template.required_category,
            {name: tuple(bounds) for name, bounds in protocol["handling_ranges_min"].items()})
        travel = source.routes.travel((template.origin_lon, template.origin_lat),
                                      (template.destination_lon, template.destination_lat))
        if travel["mode"] != "observed":
            raise ValueError("loaded route lacks direct sealed TRAIN observation")
        loaded_modes[travel["mode"]] += 1
        tasks.append(Task(task_id, task_id, template.task_type,
                          template.required_category, template.minimum_tonnage,
                          template.origin_lon, template.origin_lat,
                          template.destination_lon, template.destination_lat,
                          load, travel["minutes"], unload))
    initial = []
    for vehicle in fleet:
        row = []
        for task in tasks:
            travel = source.routes.travel((vehicle.initial_lon, vehicle.initial_lat),
                                          (task.origin_lon, task.origin_lat))
            initial_modes[travel["mode"]] += 1
            row.append(travel["minutes"])
        initial.append(tuple(row))
    successor = []
    for first, task in enumerate(tasks):
        row = []
        for second, following in enumerate(tasks):
            if first == second:
                row.append(0.0)
                continue
            travel = source.routes.travel((task.destination_lon, task.destination_lat),
                                          (following.origin_lon, following.origin_lat))
            successor_modes[travel["mode"]] += 1
            row.append(travel["minutes"])
        successor.append(tuple(row))
    due_tasks = []
    for index, (task, template) in enumerate(zip(tasks, sampled.templates)):
        earliest = min(initial[v][index] for v, vehicle in enumerate(fleet)
                       if vehicle.category == task.required_category and
                       vehicle.tonnage >= task.minimum_tonnage) + task.processing_min
        if earliest >= 715:
            raise ValueError("task earliest completion leaves no 720-minute due window")
        tier = _tier(seed, instance_id, template.business_subtype,
                     settings["urgency_mix"])
        lower, upper = settings["slack_min_ranges"][tier]
        slack = rng_for(seed, instance_id, task.task_id, "slack").uniform(lower, upper)
        due = min(720, math.ceil(max(earliest + 5,
                                     earliest + slack + 0.5 * task.processing_min) / 5) * 5)
        due_tasks.append(replace(task, due_min=due,
                                 earliest_completion_min=earliest, urgency=tier))
    day = DailyInstance(instance_id, DatasetSplit.TRAIN, fleet, tuple(due_tasks),
                        tuple(initial), tuple(successor), 720.0)
    denominator = task_count * (task_count - 1)
    trace = {"instance_id": instance_id, "scenario": scenario,
             "task_count": task_count, "template_ids": [t.template_id for t in sampled.templates],
             "vehicle_ids": [v.vehicle_id for v in fleet],
             "loaded_route_modes": dict(loaded_modes),
             "initial_route_modes": dict(initial_modes),
             "successor_route_modes": dict(successor_modes),
             "composed_successor_fraction":
                 successor_modes["composed"] / denominator if denominator else 0.0,
             "due_tier_counts": dict(Counter(t.urgency for t in due_tasks))}
    return day, trace


def assess_candidate(day, trace: dict, protocol: dict) -> dict:
    """Admit only on source quality and a complete-day construction witness."""
    reasons = []
    if trace["composed_successor_fraction"] > protocol["maximum_composed_successor_fraction"]:
        reasons.append("composed_route_share")
    if any(task.earliest_completion_min >= 720 for task in day.tasks):
        reasons.append("single_task_horizon")
    if reasons:
        return {"accepted": False, "reasons": reasons,
                "baseline_metrics": {}, "witness_rule": None}
    baselines = {rule: evaluate_rule(day, rule) for rule in ("ect", "edd", "min_slack")}
    feasible = [rule for rule, result in baselines.items() if result["within_720"]]
    if not feasible:
        reasons.append("no_constructive_720_witness")
    witness = min(feasible, key=lambda rule: (baselines[rule]["makespan_min"], rule)) if feasible else None
    action_hash = None
    if witness is not None:
        schedule = dispatch_schedule(day, witness)
        encoded = json.dumps(schedule.action_pairs, separators=(",", ":")).encode("utf-8")
        action_hash = hashlib.sha256(encoded).hexdigest()
    return {"accepted": not reasons, "reasons": reasons,
            "baseline_metrics": baselines, "witness_rule": witness,
            "witness_action_pairs_sha256": action_hash}
