"""Read-only fixed-state diagnostic contracts, with literal expectations."""
import copy
import importlib
import importlib.util
import math
import numpy as np
import pytest
import torch
from tests.day.test_ppo_signal_kernel import fixture, day


def module():
    name = 'experiments.ppo_state_shift_audit_20261009'
    assert importlib.util.find_spec(name) is not None, 'fixed-state audit is missing'
    return importlib.import_module(name)


def test_exact_categorical_kl_not_sampled_action_estimator():
    # Replacing full categorical KL by a single chosen action must break this.
    row = module().distribution_shift(np.log([.75, .25]), np.log([.25, .75]), 0)
    assert row['kl'] == pytest.approx(.5 * math.log(3))
    assert row['chosen_probability_delta'] == pytest.approx(-.5)
    assert row['bc_greedy_probability_delta'] == pytest.approx(-.5)
    assert row['greedy_changed'] and row['greedy_index'] == 1
    assert row['bc_entropy'] == pytest.approx(-.75*math.log(.75)-.25*math.log(.25))


def test_logit_offset_invariant_and_equal_policy_is_zero():
    a = np.array([100., 101., 99.])
    row = module().distribution_shift(a, a+1e4, 2)
    assert row['kl'] == pytest.approx(0, abs=1e-12)
    assert not row['greedy_changed']
    assert row['chosen_probability_delta'] == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize('a,b,index', [([],[],0),([0],[float('nan')],0),([0],[0,1],0),([0],[0],1),([0],[0],True)])
def test_invalid_distribution_is_rejected(a,b,index):
    with pytest.raises(ValueError): module().distribution_shift(a,b,index)


def test_real_replay_preserves_weights_modes_grads_and_rng():
    model,schema,_ = fixture()
    model.train()
    for parameter in model.parameters(): parameter.grad = torch.ones_like(parameter)
    weights = copy.deepcopy(model.state_dict())
    grads = [p.grad.clone() for p in model.parameters()]
    rng = torch.get_rng_state().clone()
    row = module().replay_path({'bc':model,'same':copy.deepcopy(model)},day(),schema,[(0,0),(1,1)])
    assert row['complete'] and row['total_tardiness'] == 0
    # Each task has five loading plus five unloading minutes; parallel routes
    # finish at 10, not 5. This literal is independent of the audit.
    assert row['makespan'] == 10 and len(row['states']) == 2
    assert all(x['models']['same']['kl'] == pytest.approx(0,abs=1e-10) for x in row['states'])
    assert model.training and torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(weights[k],v) for k,v in model.state_dict().items())
    assert all(torch.equal(g,p.grad) for g,p in zip(grads,model.parameters()))


@pytest.mark.parametrize('actions', [[(0,0)],[(0,0),(0,0)],[(0,3),(0,1)]])
def test_replay_requires_complete_feasible_unique_day(actions):
    model,schema,_ = fixture()
    with pytest.raises(ValueError): module().replay_path({'bc':model},day(),schema,actions)


def test_midpath_stop_discards_incomplete_diagnostic_and_restores_mode():
    model,schema,_ = fixture(); model.train()
    calls = []
    def stop():
        calls.append(1); return len(calls)>1
    with pytest.raises(TimeoutError): module().replay_path({'bc':model},day(),schema,[(0,0),(1,1)],should_stop=stop)
    assert model.training


@pytest.mark.parametrize('owner,coord,closed,locks,elapsed,complete',[
    (True,True,True,True,100,True),(True,False,True,True,100,False),
    (False,True,True,True,100,False),(True,True,False,True,100,False),
    (True,True,True,False,100,False),(True,True,True,True,5400,False)])
def test_completion_requires_actual_exits_closed_budget_and_no_locks(owner,coord,closed,locks,elapsed,complete):
    assert hasattr(module(),'complete_gate'), 'audit completion gate is missing'
    source=dict(status='paths_complete',paths_completed=24,states_completed=1920,
        safety_verified=True,weights_unchanged=True,formal_data_modified=False,
        sampling_calls=0,optimization_calls=0,aggregate={'not_yet_authorized':True})
    result=module().complete_gate(source,owner_exited=owner,coordinator_exited=coord,
        closed=closed,locks_clear=locks,elapsed=elapsed)
    assert result['complete']==complete
    if not complete: assert 'aggregate' not in result


def test_training_selector_rejects_nontrain_and_uses_sorted_first_four_each():
    from dataclasses import replace
    from vehicle_task_rl.domain import DatasetSplit
    assert hasattr(module(),'select_training'), 'TRAIN-only selector is missing'
    rows=[day(f'train-{n}-{i:03d}',n) for n in (60,80,100) for i in range(5)]
    selected=module().select_training(list(reversed(rows)))
    assert [d.instance_id for d in selected]==[f'train-{n}-{i:03d}' for n in (60,80,100) for i in range(4)]
    with pytest.raises(ValueError): module().select_training(rows+[rows[0]])
    with pytest.raises(ValueError): module().select_training([replace(d,split=DatasetSplit.VALIDATION) for d in rows])


def test_current_source_gate_required_before_owned_launch(tmp_path):
    import runpy
    path=__import__('pathlib').Path('diagnostics/ppo_state_shift_audit_20261009/coordinator.py')
    assert path.exists(), 'audit coordinator missing'
    c=runpy.run_path(str(path))
    gate=tmp_path/'gate.json'
    gate.write_text(__import__('json').dumps({'source_hashes':{'a':'abc'},'exit_code':0,'critical':0,'important':0}))
    assert c['require_gate'](gate,{'a':'abc'})['exit_code']==0
    with pytest.raises(ValueError): c['require_gate'](gate,{'a':'changed'})
    gate.write_text(__import__('json').dumps({'source_hashes':{'a':'abc'}}))
    with pytest.raises(ValueError): c['require_gate'](gate,{'a':'abc'})
    with pytest.raises(ValueError): c['require_gate'](gate,{'a':'abc'},review=True)


def test_endpoint_metadata_bound_to_full_frozen_protocol_not_parent_only():
    assert hasattr(module(),'validate_endpoint'), 'full endpoint binding API missing'
    identity={'parent_hash':'p','protocol_hash':'protocol','source_hashes':{'source':'sha'},
        'dataset_approval':{'day_version':2},'normalization_hash':'norm'}
    state={'run':'ppo_signal_factorial_20261009','seed':71091001,'arm':'mc_shared','blocks_completed':1,
        'identity':identity,'counts':[4]*4+[0]*8,'gae_lambda':1.,'resume_authorized':False,
        'model_state':{'real':torch.tensor([1.])}}
    assert module().validate_endpoint(state,identity,arm='mc_shared',block=1,counts=[4]*4+[0]*8)
    foreign=copy.deepcopy(state); foreign['identity']['protocol_hash']='other'
    with pytest.raises(ValueError): module().validate_endpoint(foreign,identity,arm='mc_shared',block=1,counts=[4]*4+[0]*8)
    foreign=copy.deepcopy(state); foreign['counts'][0]=3
    with pytest.raises(ValueError): module().validate_endpoint(foreign,identity,arm='mc_shared',block=1,counts=[4]*4+[0]*8)


def test_cache_binding_requires_original_identity_and_all_train_ids():
    assert hasattr(module(),'validate_cache'), 'cache identity binding API missing'
    approval={'day_version':2}
    # The old runner's real completed cache phase is terminal, not complete.
    state={'phase':'terminal','collected':[{'instance_id':f'train-{i}','file':f'day-{i:03d}.pt','sha256':'a'*64} for i in range(300)],
        'identity':{'config':{'run':'critic_warmup_probe_20261006','seed':20261006},'parent':'p','approval':approval}}
    assert module().validate_cache(state,parent_hash='p',approval=approval)
    foreign=copy.deepcopy(state); foreign['identity']['parent']='other'
    with pytest.raises(ValueError): module().validate_cache(foreign,parent_hash='p',approval=approval)
    foreign=copy.deepcopy(state); foreign['collected'][1]['instance_id']='train-0'
    with pytest.raises(ValueError): module().validate_cache(foreign,parent_hash='p',approval=approval)
