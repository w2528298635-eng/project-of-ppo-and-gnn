"""Boundary adapter must route one new owned run without changing sealed files."""
import importlib
import importlib.util
import json
from pathlib import Path
import pytest
import torch


def fixed():
    name='experiments.ppo_action_branch_fixed_20261010'
    assert importlib.util.find_spec(name) is not None, 'Fixed formal boundary missing'
    return importlib.import_module(name)


def test_real_worker_tensorization_matches_verified_entry_and_restores_globals():
    from experiments import ppo_action_branch_audit_20261010 as old,ppo_gradient_components_20261009 as g
    from experiments.ppo_action_branch_cache_entry_20261010 import prepare_signals
    from experiments.critic_probe.trajectory import load_day_verified
    root=Path(__file__).resolve().parents[2]
    gate=json.loads((root/'diagnostics/ppo_action_branch_audit_20261010/input_gate.json').read_text(encoding='utf-8'))
    records=[load_day_verified(Path(e['path']),e['sha256']) for e in gate['entries']]
    expected=prepare_signals(records)['mc'];original=(old.RUN,old.worker_command,g.validate_record)
    api=fixed()
    with api.runtime():
        assert old.RUN==api.RUN and old.RUN!=original[0]
        # Exactly the old worker's conversion boundary, with only its NumPy layout adapted.
        actual=torch.cat([torch.as_tensor(g.validate_record(r),dtype=torch.float32) for r in records])
        assert torch.equal(actual,expected) and actual.shape==(960,)
        command=old.worker_command(12,'a'*32)
        assert command[command.index('-m')+1]=='experiments.ppo_action_branch_fixed_20261010'
    assert (old.RUN,old.worker_command,g.validate_record)==original


def test_adapter_restores_on_failure_and_does_not_extend_original_deadline():
    from experiments import ppo_action_branch_audit_20261010 as old,ppo_gradient_components_20261009 as g
    before=(old.RUN,old.worker_command,g.validate_record,old.EPOCH,old.DEADLINE,old.LIMIT)
    api=fixed()
    with pytest.raises(RuntimeError):
        with api.runtime():raise RuntimeError('Boundary failure')
    assert (old.RUN,old.worker_command,g.validate_record,old.EPOCH,old.DEADLINE,old.LIMIT)==before
    assert api.EPOCH==1791611900 and api.DEADLINE==1791626300 and api.LIMIT==14400
