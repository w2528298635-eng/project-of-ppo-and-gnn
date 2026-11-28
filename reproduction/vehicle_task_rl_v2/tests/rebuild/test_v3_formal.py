"""Formal V3 splits and quotas must be frozen before any model result exists."""

from dataclasses import replace

import pytest

from vehicle_task_rl.rebuild.v3_formal import (
    TrainMoments, allocate_counts, complete_day_signature, load_cohort,
    make_formal_day, split_template_pools,
)
from vehicle_task_rl.synthetic.schema import Template


def templates():
    return tuple(Template(f"tpl-{i}", "work", "subtype", "truck", "o", "d",
                          "assigned_spec_proxy", 1.0, float(i), 0.0,
                          float(i + 1), 0.0, 1)
                 for i in range(10))


def test_template_holdout_is_deterministic_disjoint_and_keeps_each_layer():
    rows = templates()
    iid, ood = split_template_pools(rows, seed=2026110809, fraction=0.1)
    assert len(iid) == 9 and len(ood) == 1
    assert {t.template_id for t in iid}.isdisjoint(t.template_id for t in ood)
    assert split_template_pools(tuple(reversed(rows)), seed=2026110809,
                                fraction=0.1) == (iid, ood)


def test_formal_allocations_balance_all_sizes_and_scenarios():
    counts = allocate_counts(3000, (60, 80, 100),
                             ("regular", "urgent", "high_load"))
    assert sum(counts.values()) == 3000
    assert {scale: sum(value for (n, _), value in counts.items() if n == scale)
            for scale in (60, 80, 100)} == {60: 1000, 80: 1000, 100: 1000}
    assert {scenario: sum(value for (_, s), value in counts.items() if s == scenario)
            for scenario in ("regular", "urgent", "high_load")} == {
                "regular": 1000, "urgent": 1000, "high_load": 1000}
    with pytest.raises(ValueError):
        allocate_counts(10, (60, 80, 100), ("regular", "urgent"))


def test_day_signature_ignores_task_order_but_not_due_or_fleet():
    from tests.rebuild.test_v3_pilot import fixture_protocol, fixture_source
    from vehicle_task_rl.rebuild.v3_pilot import make_candidate

    day, trace = make_candidate(fixture_source(), fixture_protocol(),
                                instance_id="v3-pilot-signature", task_count=2,
                                scenario="regular")
    original = complete_day_signature(day, trace)
    permuted = replace(day, tasks=tuple(reversed(day.tasks)))
    alternate_trace = dict(trace, template_ids=list(reversed(trace["template_ids"])))
    assert complete_day_signature(permuted, alternate_trace) == original
    changed = replace(day, tasks=(replace(day.tasks[0], due_min=day.tasks[0].due_min + 5),
                                  day.tasks[1]))
    assert complete_day_signature(changed, trace) != original


def test_new_test_cohort_cannot_be_opened_by_default(tmp_path):
    import json

    manifest = {"complete": True, "records": [{"cohort": "test",
                 "instance_id": "v3-test-hidden", "instance_path": "hidden.pkl",
                 "split": "test", "task_count": 60}], "files": {}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PermissionError, match="TEST"):
        load_cohort(tmp_path, "test")


def test_formal_day_has_cohort_split_and_replayable_identity():
    from tests.rebuild.test_v3_pilot import fixture_protocol, fixture_source

    day, trace, verdict = make_formal_day(
        fixture_source(), fixture_protocol(), cohort="development", scale=2,
        scenario="regular", slot=0, attempt=0)
    assert day.split.value == "validation"
    assert day.instance_id == "v3-development-2-regular-000000-00"
    assert verdict["accepted"] is True
    assert complete_day_signature(day, trace) == complete_day_signature(
        *make_formal_day(fixture_source(), fixture_protocol(),
                         cohort="development", scale=2, scenario="regular",
                         slot=0, attempt=0)[:2])
    with pytest.raises(ValueError, match="cohort"):
        make_formal_day(fixture_source(), fixture_protocol(), cohort="unknown",
                        scale=2, scenario="regular", slot=0, attempt=0)


def test_train_only_streaming_moments_match_population_statistics():
    import numpy as np
    from tests.rebuild.test_v3_pilot import fixture_protocol, fixture_source

    source = fixture_source()
    first, _, _ = make_formal_day(source, fixture_protocol(), cohort="train",
                                  scale=2, scenario="regular", slot=0, attempt=0)
    second, _, _ = make_formal_day(source, fixture_protocol(), cohort="train",
                                   scale=3, scenario="regular", slot=1, attempt=0)
    moments = TrainMoments()
    moments.add(first)
    moments.add(second)
    result = moments.finish()
    values = [task.due_min for day in (first, second) for task in day.tasks]
    assert result["continuous_mean"]["due_min"] == pytest.approx(float(np.mean(values)))
    assert result["continuous_std"]["due_min"] == pytest.approx(max(float(np.std(values)), 1e-8))
    with pytest.raises(ValueError, match="TRAIN"):
        moments.add(replace(first, split=first.split.VALIDATION))
