"""Stage C representation verdict and continuous wall-clock safety gate."""

import pytest


def budget():
    return {"stage": "C", "status": "stage_c_active",
            "stage_limits_seconds": {"C": 43200},
            "calendar_deadline_utc_epoch": 200000,
            "sessions": [{"stage": "B3", "start_utc_epoch": 100,
                          "end_utc_epoch": 200, "elapsed_seconds": 100},
                         {"stage": "C", "start_utc_epoch": 1000,
                          "end_utc_epoch": None, "elapsed_seconds": None}]}


def test_stage_c_budget_counts_design_and_safety_tail():
    from experiments.ppo_rebuild_stage_c_20261110 import check_stage_c_budget

    assert check_stage_c_budget(budget(), now=1000 + 43200 - 1801,
                                expected_start=1000) == 41399
    with pytest.raises(TimeoutError):
        check_stage_c_budget(budget(), now=1000 + 43200 - 1800,
                             expected_start=1000)
    altered = budget()
    altered["sessions"][-1]["start_utc_epoch"] = 2000
    with pytest.raises(ValueError, match="start"):
        check_stage_c_budget(altered, now=3000, expected_start=1000)


def test_representation_gate_requires_v3_not_old_and_all_contrasts():
    from experiments.ppo_rebuild_stage_c_20261110 import representation_gate

    good = {"architecture": "v3", "steps": 600, "label_count": 96,
            "final_hit_rate": .96,
            "counterexample_initial_hits": {f"v3c-{i}": True for i in range(5)}}
    assert representation_gate(good) is True
    assert representation_gate({**good, "final_hit_rate": .94}) is False
    bad = {**good, "counterexample_initial_hits": {"v3c-0": False}}
    assert representation_gate(bad) is False
