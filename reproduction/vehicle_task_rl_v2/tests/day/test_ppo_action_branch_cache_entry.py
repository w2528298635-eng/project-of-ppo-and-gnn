"""Real sealed-cache entry regression; no formal experiment or optimizer."""
import importlib
import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[2]


def entry():
    name='experiments.ppo_action_branch_cache_entry_20261010'
    assert importlib.util.find_spec(name) is not None, 'Corrected cache entry missing'
    return importlib.import_module(name)


@pytest.fixture(scope='module')
def sealed_cache():
    from experiments.critic_probe.trajectory import load_day_verified
    gate=json.loads((ROOT/'diagnostics/ppo_action_branch_audit_20261010/input_gate.json').read_text(encoding='utf-8'))
    records=[load_day_verified(Path(e['path']),e['sha256']) for e in gate['entries']]
    return gate,records


def test_negative_stride_real_mc_converts_without_changing_float32_signals(sealed_cache):
    # Removing the contiguous copy must reproduce the real torch conversion failure.
    from experiments.ppo_gradient_components_20261009 import validate_record
    _,records=sealed_cache
    raw=validate_record(records[0])
    assert raw.strides[0]<0
    with pytest.raises(ValueError,match='negative'):
        torch.as_tensor(raw,dtype=torch.float32)
    pool=entry().prepare_signals(records)
    expected_mc=torch.tensor([sum(r['rewards'][i:]) for r in records for i in range(r['scale'])],dtype=torch.float32)
    expected_values=torch.tensor([v for r in records for v in r['old_values']],dtype=torch.float32)
    assert pool['mc'].shape==(960,) and pool['mc'].dtype==torch.float32 and pool['mc'].is_contiguous()
    torch.testing.assert_close(pool['mc'],expected_mc,rtol=2e-6,atol=2e-7)
    assert torch.equal(pool['values'],expected_values)
    for name,raw_signal in (('oldv',expected_mc-expected_values),('zero',expected_mc)):
        want=(raw_signal-raw_signal.mean())/raw_signal.std(unbiased=False).clamp_min(1e-8)
        torch.testing.assert_close(pool[name],want,rtol=2e-6,atol=2e-7)
    assert np.array_equal(raw,validate_record(records[0]))


def test_real_cache_to_frozen_bc_pair_and_sealed_output(sealed_cache,tmp_path):
    # The consumer uses the corrected conversion, not hand-written cached_mc values.
    from experiments import ppo_action_branch_audit_20261010 as sealed
    from experiments.critic_probe.trajectory import configure_determinism,load_frozen_parent
    from vehicle_task_rl.config import ExperimentConfig
    from vehicle_task_rl.synthetic.day_audit import load_day_instances
    gate,records=sealed_cache;api=entry();configure_determinism();torch.set_num_threads(2)
    assert torch.cuda.is_available(), 'Real CUDA entry verification required'
    cfg=ExperimentConfig.load(ROOT/'configs/train_day_v2.yaml')
    model,schema,_=load_frozen_parent(cfg,cfg.checkpoints_dir/'best_validation.pt',gate['parent_hash'],'cuda')
    days={d.instance_id:d for d in load_day_instances(cfg.processed_dir,'train')}
    record=records[0];day=days[record['instance_id']]
    weights={k:v.detach().clone() for k,v in model.state_dict().items()}
    rng=torch.get_rng_state().clone();gpu_rng=torch.cuda.get_rng_state_all()
    pool=api.prepare_signals(records)
    row=api.pair_from_cache(model,day,schema,record,pool,offset=0,step=54)
    assert row['instance_id']=='train-60-000' and row['step']==54
    assert row['cached_mc']==float(pool['mc'][54]) and row['cached_value']==float(pool['values'][54])
    for branch in (row['original'],row['alternative']):
        assert branch['complete'] is True and len(branch['actions'])==60 and branch['makespan']<=720
        assert branch['actions'][:54]==[list(a) for a in record['actions'][:54]]
        assert sorted(x[1] for x in branch['actions'])==list(range(60))
        assert -branch['total_reward']*sealed.REWARD_SCALE==pytest.approx(branch['total_tardiness'],abs=1e-7)
    assert len(weights)==66 and all(torch.equal(weights[k],v) for k,v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters()) and torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(a,b) for a,b in zip(gpu_rng,torch.cuda.get_rng_state_all()))
    sealed.atomic_json(tmp_path/'pair-00.json',row)
    assert sealed.read_receipt_rows(tmp_path,{'files':{'pair-00.json':sealed.sha(tmp_path/'pair-00.json')}})==[row]


def test_empty_or_mismatched_cache_signals_rejected(sealed_cache):
    _,records=sealed_cache;api=entry()
    with pytest.raises(ValueError):api.prepare_signals([])
    pool=api.prepare_signals(records)
    from types import SimpleNamespace
    with pytest.raises(ValueError):api.pair_from_cache(None,SimpleNamespace(instance_id='wrong'),None,records[0],pool,offset=0,step=54)
