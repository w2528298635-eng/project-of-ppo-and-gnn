"""Frozen micro labels are exact, pure-model states with shared action support."""

import numpy as np

from tests.day.test_tiny_overfit_probe import fleet
from experiments.tiny_overfit_probe_20261006 import build_bank, exact_reference
from vehicle_task_rl.graph.state_graph import FeatureSchema
from vehicle_task_rl.rebuild.v3_graph import V3GraphSchema


def schema():
    return V3GraphSchema(FeatureSchema(("叉车", "货车"), ("卡车运输",), {}, {}),
                         (8.0, 10.0))


def test_five_counterexample_days_are_deterministic_and_tiny():
    from vehicle_task_rl.rebuild.v3_micro import variant_days

    bank = build_bank(fleet())
    variants = variant_days(bank)
    assert variants == variant_days(bank)
    assert len(variants) == 5
    assert len({day.instance_id for day in variants}) == 5
    assert [day.n_tasks for day in variants] == [2, 4, 4, 4, 4]
    assert all(day.split.value == "train" for day in variants)
    assert all(day.h_ref == 720 for day in variants)


def test_exact_labels_use_no_certificate_and_match_both_graph_action_orders():
    from vehicle_task_rl.rebuild.v3_micro import collect_exact_labels

    bank = build_bank(fleet())[:1]
    labels, report = collect_exact_labels(bank, schema())
    assert report["case_count"] == 1
    exact = exact_reference(bank[0], lambda: False)["total_tardiness"]
    assert report["initial_exact_tardiness"][bank[0].instance_id] == exact
    assert report["main_optimal_path_tardiness"][bank[0].instance_id] == exact
    assert len(labels) >= bank[0].n_tasks
    for label in labels:
        assert label.observation.allowed_action_pairs is None
        assert label.optimal_indices
        assert set(label.optimal_indices) <= set(range(len(label.v3.base.action_pairs)))
        np.testing.assert_array_equal(label.v3.base.action_pairs, label.old.action_pairs)
        assert all(tuple(label.v3.base.action_pairs[i]) in label.optimal_pairs
                   for i in label.optimal_indices)
