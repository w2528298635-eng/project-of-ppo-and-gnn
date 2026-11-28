"""Progress ordering is the only new optimization treatment."""
import copy, importlib, importlib.util
from dataclasses import replace
import numpy as np
import pytest
import torch
from tests.day.test_ppo_signal_kernel import fixture, collect, assert_state_equal
from experiments.ppo_signal_kernel_20261009 import SignalPPO

def kernel():
    name='experiments.ppo_progress_kernel_20261009'
    assert importlib.util.find_spec(name) is not None, 'Progress-order kernel missing'
    return importlib.import_module(name)

def test_order_is_exact_permutation_and_each_prefix_balances_four_quartiles():
    # Dropping/padding/repeating states, or grouping quartiles instead of interleaving, fails.
    m,s,_=fixture(n=8); b=collect(m,s,n=8)
    order=kernel().progress_order(b,device='cpu').tolist()
    assert sorted(order)==list(range(32))
    quartiles=[(i%8)//2 for i in order]
    for start in range(0,32,4): assert sorted(quartiles[start:start+4])==[0,1,2,3]
    for q in range(4): assert len({order[i] for i,x in enumerate(quartiles) if x==q})==8

def test_order_uses_progress_not_absolute_step_for_mixed_day_sizes():
    m,s,_=fixture(n=4); b=collect(m,s,n=4); more=collect(m,s,(('b',(-1.,-2.,-3.,-4.)),),n=8)
    b.entries.extend(more.entries)
    order=kernel().progress_order(b,device='cpu').tolist()
    assert sorted(order)==list(range(48))
    qs=[(e.instance.n_tasks-int(np.count_nonzero(e.observation.remaining_mask)))*4//e.instance.n_tasks for e in b.entries]
    for start in range(0,48,4): assert sorted(qs[i] for i in order[start:start+4])==[0,1,2,3]

def test_order_reproducible_without_mutating_entries_or_pending_targets():
    m,s,_=fixture(n=8); b=collect(m,s,n=8); b.finish(1.,1.)
    entries=list(b.entries); adv=b.advantages.copy(); returns=b.returns.copy()
    torch.manual_seed(8109); a=kernel().progress_order(b,device='cpu')
    torch.manual_seed(8109); c=kernel().progress_order(b,device='cpu')
    assert torch.equal(a,c); assert b.entries==entries
    np.testing.assert_array_equal(b.advantages,adv); np.testing.assert_array_equal(b.returns,returns)

@pytest.mark.parametrize('kind',['empty','unequal','nontraining'])
def test_invalid_strata_rejected(kind):
    m,s,_=fixture(n=4); b=collect(m,s,n=4)
    if kind=='empty': b.entries=[]
    elif kind=='unequal': b.entries=b.entries[:-1]
    else:
        from vehicle_task_rl.domain import DatasetSplit
        b.entries=[replace(e,instance=replace(e.instance,split=DatasetSplit.VALIDATION)) for e in b.entries]
    with pytest.raises(ValueError): kernel().progress_order(b,device='cpu')

@pytest.mark.parametrize('mode',['normal','kl_reject','stopped'])
def test_random_control_preserves_original_weights_optimizer_and_rng(mode):
    base,s,_=fixture(n=4); b=collect(base,s,n=4); b.finish(1.,1.)
    if mode=='kl_reject': b.entries=[replace(e,old_log_prob=e.old_log_prob+2) for e in b.entries]
    a,c=copy.deepcopy(base),copy.deepcopy(base)
    oa,oc=torch.optim.Adam(a.parameters(),lr=3e-5),torch.optim.Adam(c.parameters(),lr=3e-5)
    config=dict(epochs=2,minibatch_size=8,target_kl=.02,full_buffer_diagnostics=True)
    if mode=='stopped': config['should_stop']=lambda:True
    torch.manual_seed(44); rng=torch.random.get_rng_state().clone()
    x=SignalPPO(a,oa,s,**config).update(b); after=torch.random.get_rng_state().clone()
    torch.random.set_rng_state(rng)
    y=kernel().ProgressPPO(c,oc,s,order_mode='random',**config).update(b)
    assert_state_equal(a.state_dict(),c.state_dict()); assert_state_equal(oa.state_dict(),oc.state_dict())
    assert torch.equal(after,torch.random.get_rng_state())
    assert {k:y[k] for k in x}==x

def test_balanced_real_update_keeps_ppo_constraints_and_covers_complete_epoch():
    m,s,_=fixture(n=4); b=collect(m,s,n=4); b.finish(1.,1.)
    opt=torch.optim.Adam(m.parameters(),lr=3e-5)
    p=kernel().ProgressPPO(m,opt,s,order_mode='progress_balanced',epochs=1,minibatch_size=8,target_kl=.02,full_buffer_diagnostics=True)
    row=p.update(b)
    assert row['unique_optimized_transitions']==row['optimized_transitions']==16
    assert row['optimization_coverage']==1 and row['epochs_completed']==1
    assert [row['unique_progress_'+str(q)] for q in range(4)]==[4]*4
    assert row['progress_balanced_order']==1 and row['kl_early_stop']==0
    assert p.target_kl==.02 and p.entropy_coefficient==.01 and p.max_grad_norm==.5
    assert opt.state and all(torch.isfinite(v).all() for v in m.state_dict().values())

def test_foreign_order_mode_rejected():
    m,s,_=fixture(n=4)
    with pytest.raises(ValueError): kernel().ProgressPPO(m,torch.optim.Adam(m.parameters()),s,order_mode='anything')
def test_balanced_kl_rejects_before_optimizer_and_reports_real_trigger():
    m,s,_=fixture(n=8); b=collect(m,s,n=8); b.finish(1.,1.)
    b.entries=[replace(e,old_log_prob=e.old_log_prob+2.) for e in b.entries]
    before=copy.deepcopy(m.state_dict()); opt=torch.optim.Adam(m.parameters(),lr=3e-5)
    row=kernel().ProgressPPO(m,opt,s,order_mode='progress_balanced',epochs=4,minibatch_size=8,target_kl=.02,full_buffer_diagnostics=True).update(b)
    assert row['trigger_minibatch_kl']>.03 and row['kl_trigger_batch']==1
    assert row['optimized_transitions']==row['unique_optimized_transitions']==0
    assert [row['unique_progress_'+str(q)] for q in range(4)]==[0]*4
    assert opt.state=={}; assert_state_equal(m.state_dict(),before)

def test_balanced_partial_coverage_keeps_progress_counts_equal():
    # Early stop must preserve balanced exposure prefix, not promise full coverage.
    m,s,_=fixture(n=8); b=collect(m,s,n=8); b.finish(1.,1.)
    row=kernel().ProgressPPO(m,torch.optim.Adam(m.parameters(),lr=.05),s,order_mode='progress_balanced',epochs=4,minibatch_size=8,target_kl=.02,full_buffer_diagnostics=True).update(b)
    assert row['kl_early_stop']==1 and row['trigger_minibatch_kl']>.03
    assert 0<row['optimized_transitions']<128
    counts=[row['unique_progress_'+str(q)] for q in range(4)]
    assert len(set(counts))==1 and sum(counts)==row['unique_optimized_transitions']

def test_balanced_non_divisible_minibatch_rejected_before_mutation():
    m,s,_=fixture(n=4); before=copy.deepcopy(m.state_dict())
    with pytest.raises(ValueError):
        kernel().ProgressPPO(m,torch.optim.Adam(m.parameters()),s,order_mode='progress_balanced',minibatch_size=7)
    assert_state_equal(m.state_dict(),before)
