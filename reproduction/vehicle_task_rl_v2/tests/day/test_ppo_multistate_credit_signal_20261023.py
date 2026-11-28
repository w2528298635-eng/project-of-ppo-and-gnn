"""The new signal must replay the same complete day and preserve randomness."""

import importlib
from dataclasses import replace

import numpy as np
import pytest
import torch

from tests.day.test_ppo_signal_kernel import day, fixture
from experiments import ppo_paired_advantage_20261013 as prior
from vehicle_task_rl.algorithms.ppo import RolloutBuffer
from vehicle_task_rl.graph.state_graph import build_state_graph_template


def signal():
    return importlib.import_module("experiments.ppo_multistate_credit_signal_20261023")


def test_positions_spend_four_branches_at_four_distinct_progress_points():
    assert signal().positions(60) == (0, 15, 30, 45)
    assert signal().positions(80) == (0, 20, 40, 60)
    assert signal().positions(100) == (0, 25, 50, 75)
    with pytest.raises(ValueError):
        signal().positions(3)


@pytest.mark.parametrize("mode,changed", [("first4", (0,)),
                                           ("spread4", (0, 1, 2, 3))])
def test_four_counterfactuals_are_complete_and_original_buffer_unchanged(mode, changed):
    torch.set_num_threads(1)
    sample = day("train-60-000", n=4)
    model, schema, _ = fixture(n=4)
    model.eval()
    original_weights = {key: value.clone() for key, value in model.state_dict().items()}
    global_rng = torch.get_rng_state().clone()
    buffer = RolloutBuffer()
    row = signal().rollout(model, sample, schema, mode=mode, seed=23102301,
                           buffer=buffer, should_stop=lambda: False)
    again = signal().rollout(model, sample, schema, mode=mode, seed=23102301,
                             buffer=RolloutBuffer(), should_stop=lambda: False)
    assert row == again
    assert row["changed_positions"] == changed
    assert len(row["branches"]) == 4
    assert len(buffer) == 4 and sum(item.done for item in buffer.entries) == 1
    assert len(row["original_actions"]) == 4
    assert sorted(pair[1] for pair in row["original_actions"]) == list(range(4))
    assert row["original_makespan"] <= 720
    assert row["filtered_candidates"] == 0
    for branch in row["branches"]:
        assert branch["complete"] is True
        assert len(branch["actions"]) == 4
        assert branch["makespan"] <= 720
        assert np.isfinite(branch["total_tardiness"])
        assert branch["actions"][:branch["position"]] == row["original_actions"][:branch["position"]]
    assert all(torch.equal(value, original_weights[key])
               for key, value in model.state_dict().items())
    assert torch.equal(torch.get_rng_state(), global_rng)


def test_forcing_original_pair_with_captured_suffix_rng_reproduces_exact_path():
    torch.set_num_threads(1)
    sample = day("train-60-000", n=4)
    model, schema, _ = fixture(n=4)
    model.eval()
    buffer = RolloutBuffer()
    original, checkpoints = signal()._original(model, sample, schema,
                                               build_state_graph_template(sample, schema),
                                               seed=17, buffer=buffer,
                                               should_stop=lambda: False)
    for position in range(4):
        same = signal()._continuation(
            model, sample, schema, build_state_graph_template(sample, schema),
            original["actions"][:position], original["actions"][position],
            checkpoints[position], should_stop=lambda: False)
        assert same["actions"] == original["actions"]
        assert same["total_tardiness"] == original["total_tardiness"]
        assert same["makespan"] == original["makespan"]


def test_wrong_prefix_or_forced_pair_rejects_instead_of_reordering():
    torch.set_num_threads(1)
    sample = day("train-60-000", n=4)
    model, schema, _ = fixture(n=4)
    model.eval()
    template = build_state_graph_template(sample, schema)
    original, checkpoints = signal()._original(model, sample, schema, template,
                                               seed=18, buffer=None,
                                               should_stop=lambda: False)
    with pytest.raises(ValueError):
        signal()._continuation(model, sample, schema, template,
                               [[999, 999]], original["actions"][1],
                               checkpoints[1], should_stop=lambda: False)
    with pytest.raises(ValueError):
        signal()._continuation(model, sample, schema, template,
                               original["actions"][:1], [999, 999],
                               checkpoints[1], should_stop=lambda: False)
    changed = dict(checkpoints[1], action_pairs=np.asarray([[999, 999]]))
    with pytest.raises(ValueError):
        signal()._continuation(model, sample, schema, template,
                               original["actions"][:1], original["actions"][1],
                               changed, should_stop=lambda: False)


def test_certificate_rejects_incomplete_inconsistent_and_unsafe_days():
    sample = day("train-60-000", n=4)
    model, schema, _ = fixture(n=4)
    model.eval()
    original, _ = signal()._original(
        model, sample, schema, build_state_graph_template(sample, schema),
        seed=19, buffer=None, should_stop=lambda: False)
    env = prior._env()
    env.reset(sample)
    reward = 0.
    for pair in original["actions"]:
        support = env.feasible_actions()
        index = np.flatnonzero(np.all(support == np.asarray(pair), axis=1))
        _, step_reward, done, _ = env.step(int(index[0]))
        reward += step_reward
    with pytest.raises(ValueError):
        signal()._certify(sample, env, original["actions"][:-1], reward, done)
    with pytest.raises(ValueError):
        signal()._certify(sample, env, original["actions"], reward + 1., done)
    env.completion_min[0] = 721.
    with pytest.raises(ValueError):
        signal()._certify(sample, env, original["actions"], reward, done)


@pytest.mark.parametrize("invalid_makespan", [float("nan"), -1.])
def test_certificate_rejects_nonfinite_or_negative_makespan(monkeypatch,
                                                            invalid_makespan):
    module = signal()
    sample = day("train-60-000", n=4)
    model, schema, _ = fixture(n=4)
    original, _ = module._original(
        model, sample, schema, build_state_graph_template(sample, schema),
        seed=20, buffer=None, should_stop=lambda: False)
    env = prior._env()
    env.reset(sample)
    reward = 0.
    for pair in original["actions"]:
        support = env.feasible_actions()
        index = np.flatnonzero(np.all(support == np.asarray(pair), axis=1))
        _, step_reward, done, _ = env.step(int(index[0]))
        reward += step_reward
    valid_metrics = module.compute_metrics(env)
    monkeypatch.setattr(module, "compute_metrics",
                        lambda _: replace(valid_metrics, makespan=invalid_makespan))
    with pytest.raises(ValueError):
        module._certify(sample, env, original["actions"], reward, done)
