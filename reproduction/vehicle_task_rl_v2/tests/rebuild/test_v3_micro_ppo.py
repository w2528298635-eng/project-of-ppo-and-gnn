"""Frozen small-case PPO mechanics; no formal evaluation data."""

import numpy as np
import torch
import json
from pathlib import Path


def test_ppo_return_resets_at_episode_boundary():
    from vehicle_task_rl.rebuild.v3_micro_ppo import episode_returns

    result = episode_returns(np.array([-1., -2., -3., -4.]),
                             np.array([False, True, False, True]))
    assert result.tolist() == [-3., -2., -7., -4.]


def test_full_categorical_kl_is_zero_for_identity_and_positive_for_shift():
    from vehicle_task_rl.rebuild.v3_micro_ppo import categorical_kl

    old = torch.tensor([0., 1., -1.])
    assert abs(float(categorical_kl(old, old))) < 1e-7
    assert float(categorical_kl(old, torch.tensor([1., 0., -1.]))) > 0.1


def test_micro_update_requires_complete_days_and_no_reference_labels():
    from vehicle_task_rl.rebuild.v3_micro_ppo import MicroEntry, micro_ppo_update

    assert "oracle" not in MicroEntry.__dataclass_fields__
    assert "optimal" not in MicroEntry.__dataclass_fields__
    try:
        micro_ppo_update(None, None, [], epochs=2, microbatch=16,
                         effective_batch=128, target_kl=.03)
    except ValueError as exc:
        assert "empty" in str(exc)
    else:
        raise AssertionError("empty rollout accepted")


def test_one_real_tiny_rollout_and_update_has_full_support_and_finite_metrics():
    from experiments.single_case_probe_20261006 import BANK_HASH, load_bank
    from vehicle_task_rl.graph.state_graph import FeatureSchema
    from vehicle_task_rl.rebuild.v3_graph import V3GraphSchema, build_v3_state_graph
    from vehicle_task_rl.rebuild.v3_model import V3ActorCritic
    from vehicle_task_rl.rebuild.v3_micro_ppo import (
        collect_micro_rollout, micro_ppo_update, greedy_micro_eval)

    root = Path(__file__).resolve().parents[2]
    day = load_bank(root / "results/tiny_overfit_probe_20261006/tiny_days.json", BANK_HASH)[0]
    norm = json.loads((root / "data/synthetic/real_templates_day_v31_20261110/normalization.json").read_text(encoding="utf-8"))
    schema = V3GraphSchema(FeatureSchema(tuple(norm["vehicle_categories"]),
        tuple(norm["task_types"]), norm["continuous_mean"], norm["continuous_std"]),
        (1.495, 1.6, 1.8, 2., 3., 5., 6., 8., 10.))
    from vehicle_task_rl.env.scheduling import VehicleTaskEnv
    graph = build_v3_state_graph(day, VehicleTaskEnv(balance_lambda=0).reset(day), schema)
    model = V3ActorCritic(graph.base.vehicle_x.shape[1], graph.base.task_x.shape[1],
                          graph.context.shape[1], hidden_size=16, layers=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    entries, tardiness = collect_micro_rollout(model, (day,), schema, repeats=1,
        rng=np.random.default_rng(7), device="cpu", should_stop=lambda: False)
    assert len(entries) == day.n_tasks
    assert len(tardiness) == 1
    assert entries[-1].done
    before = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    stats = micro_ppo_update(model, optimizer, entries, epochs=1, microbatch=2,
        effective_batch=4, target_kl=1., rng=np.random.default_rng(8))
    assert stats["unique_optimized"] == day.n_tasks
    assert stats["gradient_steps"] == 1
    assert stats["max_complete_categorical_kl"] >= 0
    assert any(not torch.equal(before[key], value) for key, value in model.state_dict().items())
    result = greedy_micro_eval(model, (day,), schema, device="cpu")
    assert result[day.instance_id]["within_720"]
