import copy
import random
from dataclasses import replace
import numpy as np
import pytest
import torch
from vehicle_task_rl.algorithms.ppo import PPO
from experiments.critic_probe.trajectory import configure_determinism
from experiments.ppo_update_attribution import trace as t
from tests.day.test_ppo_signal_kernel import fixture,collect,assert_state_equal

@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('mode',['normal','kl_reject','kl_after_step'])
def test_observer_on_off_equal_weights_adam_rng_indices_and_kl_stop(device,mode):
    assert device!='cuda' or torch.cuda.is_available(), 'Mandatory CUDA equivalence unavailable'
    configure_determinism()
    base,s,_=fixture(n=4)
    b=collect(base,s,(('a',(-1.,-2.,-3.,-4.)),('b',(-2.,-3.,-4.,-5.))),n=4);b.finish(1.,1.)
    base=base.to(device)
    if mode=='kl_reject': b.entries=[replace(e,old_log_prob=e.old_log_prob+2.) for e in b.entries]
    left,right=copy.deepcopy(base),copy.deepcopy(base)
    ol,orr=[torch.optim.Adam(m.parameters(),lr=.05 if mode=='kl_after_step' else 3e-5) for m in (left,right)]
    for m in (left,right):
        for p in m.parameters(): p.grad=torch.full_like(p,.123)
    cfg=dict(epochs=4,minibatch_size=8,target_kl=.02,full_buffer_diagnostics=True)
    torch.manual_seed(819); start=t.rng_snapshot()
    original=PPO(left,ol,s,**cfg).update(b); after=t.rng_snapshot()
    t.restore_rng(start)
    observed=t.trace_update(PPO(right,orr,s,**cfg),b,panel=0,stop=lambda:False)
    assert_state_equal(left.state_dict(),right.state_dict())
    assert_state_equal(ol.state_dict(),orr.state_dict())
    assert_state_equal(after,t.rng_snapshot())
    assert observed['stats']==original
    assert left.training==right.training
    for p,q in zip(left.parameters(),right.parameters()): assert_state_equal(p.grad,q.grad)
    assert sum(len(r['indices']) for r in observed['minibatches'] if r['stepped'])==original['optimized_transitions']
    with torch.random.fork_rng(devices=[0] if device=='cuda' else []):
        t.restore_rng(start)
        expected=[]
        for _ in range(4): expected.extend(torch.randperm(len(b),device=device).tolist())
    actual=[i for r in observed['minibatches'] for i in r['indices']]
    assert actual==expected[:len(actual)]
    if mode=='normal': assert observed['trigger'] is None
    else: assert observed['trigger']['stepped'] is False

def test_categorical_kl_hand_calculation_and_direction():
    a=torch.tensor([.25,.75],dtype=torch.float64);b=torch.tensor([.5,.5],dtype=torch.float64)
    assert t.categorical_kl(a,b,('id','id'))==pytest.approx(.25*np.log(.5)+.75*np.log(1.5))
    assert t.categorical_kl(a,b,('id','id'))!=t.categorical_kl(b,a,('id','id'))

def test_mismatched_action_support_rejected():
    with pytest.raises(ValueError): t.categorical_kl(torch.tensor([.5,.5]),torch.tensor([.5,.5]),('a','b'))

@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-.1])
def test_nonfinite_probabilities_fail_no_complete(bad):
    with pytest.raises((ValueError,FloatingPointError)):
        t.categorical_kl(torch.tensor([bad,1.]),torch.tensor([.5,.5]),('id','id'))

def test_gradient_day_weighting_and_sum():
    m,s,_=fixture(n=4);b=collect(m,s,(('a',(-1.,-2.,-3.,-4.)),('b',(-2.,-3.,-4.,-5.))),n=4);b.finish(1.,1.)
    p=PPO(m,torch.optim.Adam(m.parameters()),s,minibatch_size=8)
    r=t.day_gradient_report(p,b,stop=lambda:False)
    assert r['states']==32 and r['days']['a']['weight']==.5
    assert r['all']['sum_error_norm']<1e-5
    assert r['shared']['sum_error_norm']<1e-5
    assert sum(d['all_projection'] for d in r['days'].values())==pytest.approx(1,abs=2e-5)

def test_readonly_gradient_diagnostics_preserve_rng_grad_and_mode():
    m,s,_=fixture(n=4);b=collect(m,s,n=4);b.finish(1.,1.)
    for p in m.parameters():p.grad=torch.full_like(p,.4)
    before=copy.deepcopy(m.state_dict());grad=[p.grad.clone() for p in m.parameters()];rng=t.rng_snapshot()
    p=PPO(m,torch.optim.Adam(m.parameters()),s,minibatch_size=8)
    t.day_gradient_report(p,b,stop=lambda:False)
    assert m.training and p.optimizer.state=={}
    assert_state_equal(before,m.state_dict());assert_state_equal(rng,t.rng_snapshot())
    for a,b in zip(grad,m.parameters()):assert_state_equal(a,b.grad)

def test_trigger_batch_never_steps():
    m,s,_=fixture(n=4);b=collect(m,s,n=4);b.finish(1.,1.)
    b.entries=[replace(e,old_log_prob=e.old_log_prob+2) for e in b.entries]
    before=copy.deepcopy(m.state_dict());p=PPO(m,torch.optim.Adam(m.parameters()),s,target_kl=.02,full_buffer_diagnostics=True)
    r=t.trace_update(p,b,panel=0,stop=lambda:False)
    assert r['first_executed'] is None and r['trigger']['components']
    assert p.optimizer.state=={};assert_state_equal(before,m.state_dict())

def test_no_trigger_is_null():
    m,s,_=fixture();b=collect(m,s);b.finish(1.,1.)
    r=t.trace_update(PPO(m,torch.optim.Adam(m.parameters(),lr=3e-5),s,epochs=1,full_buffer_diagnostics=True),b,panel=0,stop=lambda:False)
    assert r['trigger'] is None and r['first_executed']['stepped']

def test_mandatory_frozen_bc4_formal_buffer_cuda_exact_parity(tmp_path,monkeypatch):
    import time
    from experiments.ppo_update_attribution import lifecycle
    # This integration test owns a finite monotonic window, not an old formal ledger.
    started=time.monotonic()
    monkeypatch.setattr(lifecycle,'elapsed',lambda _diagnostics:time.monotonic()-started)
    assert hasattr(t,'formal_parity_gate'), 'Formal-shape frozen BC gate is absent'
    report=t.formal_parity_gate(tmp_path)
    assert report['parent_tensors']==66 and report['paths']==16 and report['states']==1200
    assert report['exact_model_adam_rng_grad_mode_indices_trigger'] is True
    assert report['device']=='cuda' and report['minibatch_size']==32


def test_mandatory_parity_still_rejects_expired_test_budget(tmp_path,monkeypatch):
    from experiments.ppo_update_attribution import lifecycle
    monkeypatch.setattr(lifecycle,'elapsed',lambda _diagnostics:7200.)
    with pytest.raises(TimeoutError,match='Formal parity gate budget'):
        t.formal_parity_gate(tmp_path)
    assert not (tmp_path/'formal_parity.json').exists()
