"""Set-valued optimal labels must train the V3 actor without uniqueness bias."""

import math

import pytest
import torch

from experiments.tiny_overfit_probe_20261006 import build_bank
from tests.day.test_tiny_overfit_probe import fleet
from tests.rebuild.test_v3_micro import schema
from vehicle_task_rl.rebuild.v3_micro import collect_exact_labels


def test_optimal_set_loss_uses_probability_mass_of_all_tied_actions():
    from vehicle_task_rl.rebuild.v3_supervised import optimal_set_loss

    logits = torch.tensor([0.0, 0.0, 3.0, 0.0, 0.0], requires_grad=True)
    loss = optimal_set_loss(logits, (3, 2), ((0, 1), (1,)))
    expected = (-math.log(2 / (2 + math.exp(3))) + math.log(2)) / 2
    assert float(loss) == pytest.approx(expected)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_supervised_fit_one_step_is_finite_on_same_labels_for_old_and_v3():
    from vehicle_task_rl.rebuild.v3_supervised import fit_supervised

    labels, _ = collect_exact_labels(build_bank(fleet())[:1], schema())
    for architecture in ("old", "v3"):
        model, report = fit_supervised(labels, architecture=architecture,
                                       seed=20261110, steps=1, batch_size=4,
                                       hidden_size=32, device="cpu")
        assert report["architecture"] == architecture
        assert report["steps"] == 1
        assert 0 <= report["final_hit_rate"] <= 1
        assert math.isfinite(report["final_loss"])
        assert all(torch.isfinite(value).all() for value in model.state_dict().values())


def test_supervised_fit_obeys_budget_stop_before_any_update():
    from vehicle_task_rl.rebuild.v3_supervised import fit_supervised

    labels, _ = collect_exact_labels(build_bank(fleet())[:1], schema())
    with pytest.raises(TimeoutError, match="budget"):
        fit_supervised(labels, architecture="v3", seed=20261110,
                       steps=2, batch_size=4, hidden_size=32,
                       should_stop=lambda: True)
