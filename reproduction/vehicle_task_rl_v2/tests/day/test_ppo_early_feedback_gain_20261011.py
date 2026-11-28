import pytest

from experiments.ppo_early_feedback_gain_20261011 import (
    DEADLINE, EPOCH, validate_launch,
)


def valid():
    return ({'complete': True, 'passed': True, 'pair_count': 24,
             'safety_verified': True, 'weights_unchanged': True,
             'training_started': False},
            {'passed': True, 'pairs_completed': 24,
             'non_tie_pairs': 13, 'informative_days': 7,
             'informative_scales': 3},
            {'pair_count': 24, 'full_continuation_count': 48,
             'safe_720': True, 'weights_unchanged': True,
             'rng_unchanged': True, 'parent_finite_tensor_count': 66})


def test_formal_requires_sealed_gate_and_remaining_tail():
    summary, gate, receipt = valid()
    assert validate_launch(summary, gate, receipt, now=EPOCH+2000) is True
    gate['informative_days'] = 3
    with pytest.raises(ValueError):
        validate_launch(summary, gate, receipt, now=EPOCH+2000)
    gate['informative_days'] = 7
    with pytest.raises(TimeoutError):
        validate_launch(summary, gate, receipt, now=DEADLINE-1100)
