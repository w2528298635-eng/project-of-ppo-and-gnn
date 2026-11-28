"""V3 pilot generation must be model-blind and route-evidence-bound."""

from vehicle_task_rl.domain import Vehicle
from vehicle_task_rl.rebuild.route_evidence import RouteEvidence
from vehicle_task_rl.rebuild.v3_pilot import assess_candidate, make_candidate
from vehicle_task_rl.rebuild.v3_source import TrainSource
from vehicle_task_rl.synthetic.schema import Template


def fixture_source():
    routes = RouteEvidence()
    routes.observe_segment((0.0, 0.0), (1.0, 0.0), 2.0)
    routes.observe_segment((1.0, 0.0), (2.0, 0.0), 3.0)
    routes.observe_segment((2.0, 0.0), (1.0, 0.0), 4.0)
    template = Template("template", "work", "subtype", "truck", "o", "d",
                        "assigned_spec_proxy", 1.0, 1.0, 0.0, 2.0, 0.0, 1)
    vehicle = Vehicle("vehicle", "truck", 2.0, "parking", 0.0, 0.0)
    return TrainSource(routes, (template,), (vehicle,), {"truck": 1.0}, {})


def fixture_protocol():
    return {"seed": 20261108,
            "handling_ranges_min": {"truck": [1, 1]},
            "business_sampling": {"batch_fraction": 0.0, "batch_size_range": [3, 6]},
            "missing_route_policy": "test",
            "scenarios": {"regular": {"fleet_count": 1,
                                      "urgency_mix": {"urgent": 1.0},
                                      "slack_min_ranges": {"urgent": [5, 5]}}},
            "maximum_composed_successor_fraction": 0.15}


def test_pilot_candidate_has_full_route_provenance_and_independent_witness():
    day, trace = make_candidate(fixture_source(), fixture_protocol(),
                                instance_id="v3-pilot-a", task_count=2,
                                scenario="regular")
    assert day.n_tasks == 2
    assert day.h_ref == 720
    assert all(task.due_min <= 720 and task.urgency == "urgent" for task in day.tasks)
    assert trace["loaded_route_modes"] == {"observed": 2}
    assert trace["initial_route_modes"] == {"observed": 2}
    assert trace["successor_route_modes"] == {"observed": 2}
    assert trace["composed_successor_fraction"] == 0
    verdict = assess_candidate(day, trace, fixture_protocol())
    assert verdict["accepted"] is True
    assert verdict["witness_rule"] in {"ect", "edd", "min_slack"}
    assert verdict["baseline_metrics"]["ect"]["completed"] is True


def test_pilot_rejects_composed_share_over_frozen_threshold():
    day, trace = make_candidate(fixture_source(), fixture_protocol(),
                                instance_id="v3-pilot-b", task_count=2,
                                scenario="regular")
    trace["composed_successor_fraction"] = 0.16
    verdict = assess_candidate(day, trace, fixture_protocol())
    assert verdict["accepted"] is False
    assert "composed_route_share" in verdict["reasons"]


def test_same_frozen_seed_and_identity_reproduces_entire_day():
    source = fixture_source()
    protocol = fixture_protocol()
    first = make_candidate(source, protocol, instance_id="v3-pilot-repeat",
                           task_count=2, scenario="regular")
    second = make_candidate(source, protocol, instance_id="v3-pilot-repeat",
                            task_count=2, scenario="regular")
    assert first == second


def test_same_frozen_generator_accepts_new_versioned_formal_identity():
    day, _trace = make_candidate(fixture_source(), fixture_protocol(),
                                 instance_id="v3-train-60-regular-000000-00",
                                 task_count=2, scenario="regular")
    assert day.instance_id.startswith("v3-train-")
