import copy

import pytest

from experiments.ppo_early_signal_20261011 import HARD_DAYS
from experiments.ppo_early_gate_20261011 import PARENT_SHA, validate_panel, validate_bc_receipt, screen_row


def panel():
    ids = [f'train-{n}-{i:03d}' for n in (60, 80, 100) for i in range(4)]
    initial = [{'instance_id': name, 'total_tardiness': float(name in HARD_DAYS)} for name in ids]
    entries = [{'instance_id': name, 'path': f'{name}.pt', 'sha256': 'a' * 64} for name in ids]
    return {'training_ids': ids, 'entries': entries, 'parent_hash': PARENT_SHA}, initial


def test_gate_panel_is_frozen_bc_train_only():
    inputs, initial = panel()
    assert validate_panel(inputs, initial) == list(HARD_DAYS)
    bad = copy.deepcopy(initial)
    bad[1]['total_tardiness'] = 0.0
    with pytest.raises(ValueError):
        validate_panel(inputs, bad)
    bad = copy.deepcopy(inputs)
    bad['training_ids'][0] = 'val-60-000'
    with pytest.raises(ValueError):
        validate_panel(bad, initial)


def test_screen_row_requires_full_safe_pair():
    pair = {'instance_id': 'train-60-001', 'scale': 60, 'step': 0, 'complete': True,
            'original': {'complete': True, 'total_tardiness': 9.0, 'makespan': 650.0},
            'alternative': {'complete': True, 'total_tardiness': 7.0, 'makespan': 651.0}}
    assert screen_row(pair)['alternative_tardiness'] == 7.0
    pair['alternative']['makespan'] = 721.0
    with pytest.raises(ValueError):
        screen_row(pair)


def test_frozen_bc_report_is_bound_by_complete_summary_not_stale_inner_flag():
    report = {'complete': False, 'training_complete': True,
              'initial': {'train': {'days': panel()[1]}}}
    summary = {'complete': True, 'training_complete': True,
               'safety_verified': True, 'owner_exit_verified': True,
               'coordinator_exit_verified': True, 'report_sha256': 'c' * 64}
    assert validate_bc_receipt(report, summary, 'c' * 64) is True
    summary['report_sha256'] = 'd' * 64
    with pytest.raises(ValueError):
        validate_bc_receipt(report, summary, 'c' * 64)
