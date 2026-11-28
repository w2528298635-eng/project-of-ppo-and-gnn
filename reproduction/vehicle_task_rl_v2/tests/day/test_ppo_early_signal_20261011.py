"""The early feedback gate must be fixed before inspecting new pairs."""
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.ppo_early_signal_20261011 import (
    HARD_DAYS,
    inject_advantages,
    paired_advantage,
    replace_advantages,
    screen_pairs,
    selected_steps,
)


def _rows(active):
    rows = []
    for day in HARD_DAYS:
        scale = int(day.split('-')[1])
        for step in (0, scale // 20, scale // 10):
            changed = (day, step) in active
            rows.append(dict(instance_id=day, scale=scale, step=step,
                             complete=True, original_tardiness=10.,
                             alternative_tardiness=11. if changed else 10.))
    return rows


def test_early_positions_are_fixed_for_all_three_scales():
    assert selected_steps(60) == (0, 3, 6)
    assert selected_steps(80) == (0, 4, 8)
    assert selected_steps(100) == (0, 5, 10)
    with pytest.raises(ValueError):
        selected_steps(120)


def test_gate_requires_six_non_ties_across_four_days_and_two_scales():
    active = {
        ('train-60-001', 0), ('train-60-001', 3),
        ('train-80-001', 0), ('train-80-001', 4),
        ('train-100-000', 0), ('train-100-001', 0),
    }
    passed = screen_pairs(_rows(active))
    assert passed['passed'] is True
    assert passed['non_tie_pairs'] == 6
    assert passed['informative_days'] == 4
    assert passed['informative_scales'] == 3

    concentrated = {
        ('train-60-001', 0), ('train-60-001', 3),
        ('train-80-001', 0), ('train-80-001', 4),
        ('train-100-000', 0), ('train-100-000', 5),
    }
    assert screen_pairs(_rows(concentrated))['passed'] is False


def test_gate_rejects_missing_duplicate_foreign_or_incomplete_pairs():
    rows = _rows(set())
    for damaged in (rows[:-1], rows + [rows[0]],
                    [dict(rows[0], instance_id='validation-60-001'), *rows[1:]],
                    [dict(rows[0], complete=False), *rows[1:]]):
        with pytest.raises(ValueError):
            screen_pairs(damaged)


def test_branch_cost_sign_and_replacement_leave_critic_targets_unchanged():
    assert paired_advantage(8., 10., scale=4.) == .5
    assert paired_advantage(10., 8., scale=4.) == -.5
    buffer = SimpleNamespace(advantages=np.array([.2, .3, -.1]),
                             returns=np.array([1., 2., 3.]))
    original_returns = buffer.returns.copy()
    replace_advantages(buffer, {0: .5, 2: -.25})
    assert np.array_equal(buffer.advantages, np.array([.5, .3, -.25]))
    assert np.array_equal(buffer.returns, original_returns)
    with pytest.raises(ValueError):
        paired_advantage(1., float('nan'), scale=4.)


def test_injection_only_touches_predeclared_hard_day_early_actor_states():
    hard = SimpleNamespace(instance_id='train-60-001', n_tasks=60)
    easy = SimpleNamespace(instance_id='train-60-000', n_tasks=60)
    entries = [SimpleNamespace(instance=d, action_pair=(0, s), done=s == 59)
               for d in (hard, easy) for s in range(60)]
    buffer = SimpleNamespace(entries=entries, advantages=np.arange(120, dtype=float),
                             returns=np.arange(120, dtype=float) + 50)
    before_returns = buffer.returns.copy()
    rows = [{'instance_id': d.instance_id, 'actions': [[0, s] for s in range(60)],
             'complete': True} for d in (hard, easy)]
    calls = []

    def oracle(day, prefix, original, step):
        calls.append((day.instance_id, step, len(prefix)))
        return {'original_tardiness': 8., 'alternative_tardiness': 10.}

    evidence = inject_advantages(buffer, (hard, easy), rows, oracle, scale=4.)
    assert len(evidence) == 3
    assert calls == [('train-60-001', 0, 0), ('train-60-001', 3, 3),
                     ('train-60-001', 6, 6)]
    assert [buffer.advantages[s] for s in (0, 3, 6)] == [.5, .5, .5]
    assert buffer.advantages[1] == 1. and buffer.advantages[60] == 60.
    assert np.array_equal(buffer.returns, before_returns)
