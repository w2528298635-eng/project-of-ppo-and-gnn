import importlib
import json
import math
import pytest
import torch


@pytest.fixture
def audit():
    try:
        return importlib.import_module('experiments.ppo_gradient_components_20261009')
    except ModuleNotFoundError:
        pytest.fail('new read-only gradient API is missing')


def test_separate_gradients_sum_without_parameter_or_grad_mutation(audit,tmp_path):
    # Catches mixing entropy into policy, wrong coefficient, mutation, or non-JSON output.
    p=torch.nn.Parameter(torch.tensor([1.,2.],dtype=torch.float64))
    policy=2*p[0]+3*p[1];entropy=-.01*(5*p[0]+7*p[1]);value=.5*(p[0]-p[1])**2
    before=p.detach().clone()
    result=audit.component_gradients({'shared':[p]},policy,entropy,value)
    assert torch.equal(p,before) and p.grad is None
    group=result['groups']['shared']
    assert group['policy_norm']==pytest.approx(math.sqrt(13))
    assert group['entropy_norm']==pytest.approx(math.sqrt(.05**2+.07**2))
    assert group['value_norm']==pytest.approx(math.sqrt(2))
    assert group['combined_norm']==pytest.approx(math.sqrt(.95**2+3.93**2))
    assert group['sum_error_max']<1e-12
    audit.atomic_json(tmp_path/'row.json',result)
    assert json.loads((tmp_path/'row.json').read_text())==result


def test_zero_and_unused_gradients_are_finite_json(audit):
    p=torch.nn.Parameter(torch.tensor([0.],dtype=torch.float64));q=torch.nn.Parameter(torch.tensor([1.],dtype=torch.float64))
    row=audit.component_gradients({'shared':[p],'head':[q]},p.sum()*0,p.sum()*0,p.sum()*0)
    assert row['groups']['head']['combined_norm']==0
    assert row['groups']['shared']['policy_entropy_cosine'] is None
    json.dumps(row,allow_nan=False)


@pytest.mark.parametrize('bad',[float('nan'),float('inf')])
def test_nonfinite_loss_is_rejected(audit,bad):
    p=torch.nn.Parameter(torch.tensor([1.]));loss=p.sum()*bad
    with pytest.raises((ValueError,FloatingPointError)):
        audit.component_gradients({'shared':[p]},loss,p.sum(),p.sum())


def test_duplicate_parameter_group_rejected(audit):
    p=torch.nn.Parameter(torch.tensor([1.]))
    with pytest.raises(ValueError):audit.component_gradients({'a':[p],'b':[p]},p.sum(),p.sum(),p.sum())


def test_completed_gate_requires_clean_real_exit_budget_and_finite_coverage(audit):
    row={'status':'gradients_complete','paths_completed':12,'states_completed':36,'safety_verified':True,
         'weights_unchanged':True,'formal_data_modified':False,'sampling_calls':0,'optimization_calls':0,'aggregate':{'x':1}}
    kwargs=dict(owner_exited=True,coordinator_exited=True,closed=True,locks_clear=True,elapsed=100.)
    assert audit.complete_gate(row,**kwargs)['complete'] is True
    for key in ('owner_exited','coordinator_exited','closed','locks_clear'):
        failed=audit.complete_gate(row,**{**kwargs,key:False})
        assert failed['complete'] is False and 'aggregate' not in failed
    assert not audit.complete_gate(row,**{**kwargs,'elapsed':10800.})['complete']


def test_state_selection_is_exact_completed_step_not_rounding(audit):
    assert audit.selected_steps(60)==(0,30,54)
    assert audit.selected_steps(80)==(0,40,72)
    assert audit.selected_steps(100)==(0,50,90)
    with pytest.raises(ValueError):audit.selected_steps(4)


def test_normalization_matches_original_float32_population_not_sample_std(audit):
    got=audit.normalize_advantages([1.,3.])
    assert got.tolist()==[-1.,1.]
    assert audit.normalize_advantages([2.,2.]).tolist()==[0.,0.]
    with pytest.raises(ValueError):audit.normalize_advantages([])


def test_gradient_probe_rejects_preexisting_grad_instead_of_destroying_it(audit):
    p=torch.nn.Parameter(torch.tensor([1.]));p.grad=torch.ones_like(p)
    with pytest.raises(ValueError):audit.component_gradients({'shared':[p]},p.sum(),p.sum(),p.sum())
    assert p.grad.item()==1.


def test_real_graph_gradient_rows_preserve_weights_rng_and_serialize(audit,tmp_path):
    import copy
    from tests.day.test_ppo_signal_kernel import fixture
    model,schema,graph=fixture()
    weights=copy.deepcopy(model.state_dict());rng=torch.get_rng_state().clone()
    with torch.no_grad():old=float(model(graph)[1])
    rows,pooled=audit.gradient_rows(model,[{'graph':graph,'chosen':0,'advantage':1.,'old_value':old,'mc_return':0.},
                                         {'graph':graph,'chosen':1,'advantage':-1.,'old_value':old,'mc_return':0.}])
    assert len(rows)==2 and pooled['states']==2
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(weights[k],v) for k,v in model.state_dict().items())
    assert torch.equal(rng,torch.get_rng_state())
    assert pooled['groups']['all']['sum_error_max']<1e-5
    audit.atomic_json(tmp_path/'result.json',{'rows':rows,'pooled':pooled})
    assert json.loads((tmp_path/'result.json').read_text())['pooled']['states']==2


def test_complete_replay_of_literal_safe_path_without_model_forward(audit):
    import numpy as np
    from tests.day.test_ppo_signal_kernel import fixture,day
    from experiments.critic_probe.trajectory import REWARD_SCALE
    model,schema,_=fixture();d=day('train-60-000',60)
    rewards=[-10.*(i//2)/REWARD_SCALE for i in range(60)]
    record={'instance_id':d.instance_id,'scale':60,'complete':True,'actor_equal':True,
      'features':torch.zeros((60,16)),'old_values':torch.zeros(60),
      'rewards':rewards,'returns':torch.tensor(np.cumsum(rewards[::-1])[::-1].copy()),
      'dones':[False]*59+[True],'actions':[(i%2,i) for i in range(60)],
      'allowed_actions':[[[v,t] for v in range(2) for t in sorted(range(i,60),key=str)] for i in range(60)],
      'total_tardiness_min':8700.,'max_finish_min':300.}
    samples,path=audit.replay_selected(d,schema,record,torch.zeros(60))
    assert [x['step'] for x in samples]==[0,30,54]
    assert path['complete'] and path['total_tardiness_min']==8700. and path['max_finish_min']==300.
    record['actions'][0]=(0,1)
    with pytest.raises(ValueError):audit.replay_selected(d,schema,record,torch.zeros(60))


@pytest.mark.parametrize('field,value',[('complete',False),('instance_id','validation-60-000'),
     ('max_finish_min',721.),('total_tardiness_min',float('nan'))])
def test_bad_cache_record_rejected_before_forward(audit,field,value):
    row={'instance_id':'train-60-000','scale':60,'complete':True,'actor_equal':True,
      'features':torch.zeros((60,16)),'old_values':torch.zeros(60),'returns':torch.zeros(60),
      'rewards':[0.]*60,'dones':[False]*59+[True],'actions':[(0,i) for i in range(60)],
      'allowed_actions':[[[0,i]] for i in range(60)],'total_tardiness_min':0.,'max_finish_min':600.}
    row[field]=value
    with pytest.raises(ValueError):audit.validate_record(row)
