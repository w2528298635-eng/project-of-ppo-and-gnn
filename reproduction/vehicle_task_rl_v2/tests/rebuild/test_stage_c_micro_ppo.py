"""Precommitted Stage C micro PPO gate and source/budget checks."""

def test_micro_gate_is_final_endpoint_not_best_or_training_reference():
    from experiments.ppo_rebuild_stage_c_micro_20261110 import micro_seed_gate

    four = {"diagnostic_tiny_0_4": {"tardiness_min": 31., "within_720": True},
            "diagnostic_tiny_1_4": {"tardiness_min": 34., "within_720": True}}
    six = {f"diagnostic_tiny_{i}_{n}": {"tardiness_min": value,
                                      "within_720": True}
           for i, n, value in [(2, 6, 72.), (3, 6, 79.), (4, 8, 167.), (5, 8, 159.)]}
    final = four | six
    assert micro_seed_gate({key: {**item, "tardiness_min": item["tardiness_min"] + 30}
                            for key, item in final.items()}, final) is True
    bad = {key: dict(item) for key, item in final.items()}
    bad["diagnostic_tiny_0_4"]["tardiness_min"] = 32.
    assert micro_seed_gate({key: {**item, "tardiness_min": item["tardiness_min"] + 30}
                            for key, item in final.items()}, bad) is False
    bad = {key: dict(item) for key, item in final.items()}
    bad["diagnostic_tiny_5_8"]["within_720"] = False
    assert micro_seed_gate({key: {**item, "tardiness_min": item["tardiness_min"] + 30}
                            for key, item in final.items()}, bad) is False
