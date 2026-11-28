"""The only actor treatment is subtraction of the float32 batch mean."""
import copy
import importlib
import importlib.util
from dataclasses import replace
import numpy as np
import pytest
import torch
from tests.day.test_ppo_signal_kernel import fixture, collect, assert_state_equal
from experiments.ppo_progress_kernel_20261009 import ProgressPPO
from experiments.ppo_actor_baseline_pair_20261010 import signal_buffer


def kernel():
    name='experiments.ppo_mean_center_kernel_20261010'
    assert importlib.util.find_spec(name) is not None, 'Mean-centering treatment missing'
    return importlib.import_module(name)


def test_only_mean_subtraction_changes_zero_mc_signal_without_changing_scale():
    raw=torch.tensor([-2.,0.],dtype=torch.float32)
    before=raw.clone()
    assert torch.equal(kernel().normalize_advantages(raw,center=True),torch.tensor([-1.,1.]))
    assert torch.equal(kernel().normalize_advantages(raw,center=False),torch.tensor([-2.,0.]))
    assert torch.equal(raw,before)
    for center in (False,True):
        assert torch.equal(kernel().normalize_advantages(torch.zeros(4),center=center),torch.zeros(4))
    assert torch.equal(kernel().normalize_advantages(torch.tensor([-1.,-1.]),center=False),torch.tensor([-1e8,-1e8]))


@pytest.mark.parametrize('bad',[torch.tensor([]),torch.tensor([float('nan')]),torch.tensor([float('inf')]),torch.zeros(2,2)])
def test_invalid_actor_signal_rejected_before_optimizer(bad):
    with pytest.raises((ValueError,FloatingPointError)):
        kernel().normalize_advantages(bad,center=False)


@pytest.mark.parametrize('mode',['normal','kl_reject','stopped'])
def test_centered_mc_zero_control_preserves_weights_adam_and_rng(mode):
    base,s,_=fixture(n=4); b=collect(base,s,n=4); b.finish(1.,1.)
    if mode=='kl_reject': b.entries=[replace(e,old_log_prob=e.old_log_prob+2.) for e in b.entries]
    a,c=copy.deepcopy(base),copy.deepcopy(base)
    oa,oc=torch.optim.Adam(a.parameters(),lr=3e-5),torch.optim.Adam(c.parameters(),lr=3e-5)
    config=dict(epochs=2,minibatch_size=8,target_kl=.02,full_buffer_diagnostics=True)
    if mode=='stopped':config['should_stop']=lambda:True
    torch.manual_seed(122); rng=torch.get_rng_state().clone()
    x=ProgressPPO(a,oa,s,order_mode='random',**config).update(signal_buffer(b,'mc_zero'))
    after=torch.get_rng_state().clone(); torch.set_rng_state(rng)
    y=kernel().MeanCenterPPO(c,oc,s,center=True,**config).update(b)
    assert_state_equal(a.state_dict(),c.state_dict());assert_state_equal(oa.state_dict(),oc.state_dict())
    assert torch.equal(after,torch.get_rng_state())
    assert {k:y[k] for k in x}==x
    assert y['mean_subtracted']==1.


def test_std_only_real_update_is_finite_and_preserves_raw_mc_and_critic_targets():
    base,s,_=fixture(n=4); b=collect(base,s,n=4); b.finish(1.,1.)
    old_adv=b.advantages.copy(); old_returns=b.returns.copy()
    a,c=copy.deepcopy(base),copy.deepcopy(base)
    oa,oc=torch.optim.Adam(a.parameters(),lr=3e-5),torch.optim.Adam(c.parameters(),lr=3e-5)
    cfg=dict(epochs=1,minibatch_size=16,target_kl=.02,full_buffer_diagnostics=True)
    torch.manual_seed(48);rng=torch.get_rng_state().clone()
    x=kernel().MeanCenterPPO(a,oa,s,center=True,**cfg).update(b)
    torch.set_rng_state(rng)
    p=kernel().MeanCenterPPO(c,oc,s,center=False,**cfg);y=p.update(b)
    assert y['mean_subtracted']==0. and y['optimized_transitions']==16
    assert y['zero_mc_nonzero_actor_signal']==0.
    assert x['value_loss']==y['value_loss'] and x['return_mean']==y['return_mean']
    assert any(not torch.equal(v,c.state_dict()[k]) for k,v in a.state_dict().items())
    assert all(np.isfinite(v) for v in y.values())
    assert p.target_kl==.02 and p.entropy_coefficient==.01 and p.max_grad_norm==.5
    np.testing.assert_array_equal(b.advantages,old_adv);np.testing.assert_array_equal(b.returns,old_returns)


def test_std_only_kl_rejection_still_precedes_optimizer():
    m,s,_=fixture(n=4);b=collect(m,s,n=4);b.finish(1.,1.)
    b.entries=[replace(e,old_log_prob=e.old_log_prob+2.) for e in b.entries]
    before=copy.deepcopy(m.state_dict());opt=torch.optim.Adam(m.parameters(),lr=3e-5)
    row=kernel().MeanCenterPPO(m,opt,s,center=False,epochs=4,minibatch_size=8,target_kl=.02,full_buffer_diagnostics=True).update(b)
    assert row['trigger_minibatch_kl']>.03 and row['optimized_transitions']==0
    assert opt.state=={};assert_state_equal(m.state_dict(),before)
