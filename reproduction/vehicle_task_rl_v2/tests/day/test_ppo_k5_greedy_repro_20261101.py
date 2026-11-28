"""A changed greedy choice must be attributed only on identical state graphs."""

import pytest

from experiments.ppo_k5_greedy_repro_20261101 import compare_day


def _row(device, action, graph="same", logits="l0", gap=0.001):
    return {"device": device, "steps": [{"graph_sha256": graph,
            "logits_sha256": logits, "action_pair": action,
            "top_two_gap": gap}]}


def test_cuda_choice_flip_requires_identical_graph():
    rows = [_row("cuda", [0, 1]), _row("cuda", [1, 1], logits="l1"),
            _row("cuda", [0, 1]), _row("cpu", [0, 1]),
            _row("cpu", [0, 1])]
    result = compare_day(rows)
    assert result["cuda_first_action_flip"] == 0
    assert result["cpu_cuda_first_action_flip"] == 0


def test_graph_mismatch_before_first_choice_is_not_numerical_evidence():
    rows = [_row("cuda", [0, 1]), _row("cuda", [1, 1], graph="changed"),
            _row("cuda", [0, 1]), _row("cpu", [0, 1]),
            _row("cpu", [0, 1])]
    with pytest.raises(ValueError, match="graph"):
        compare_day(rows)


def test_cross_device_flip_is_separate_from_cuda_reproducibility():
    rows = [_row("cuda", [0, 1]) for _ in range(3)] + [
        _row("cpu", [1, 1], logits="cpu1"),
        _row("cpu", [1, 1], logits="cpu1")]
    result = compare_day(rows)
    assert result["cuda_first_action_flip"] is None
    assert result["cpu_cuda_first_action_flip"] == 0


def test_silent_logit_variation_is_recorded_without_claiming_flip():
    rows = [_row("cuda", [0, 1], logits="l0"),
            _row("cuda", [0, 1], logits="l1"),
            _row("cuda", [0, 1], logits="l0"),
            _row("cpu", [0, 1]), _row("cpu", [0, 1])]
    result = compare_day(rows)
    assert result["cuda_first_logit_difference"] == 0
    assert result["cuda_first_action_flip"] is None
