"""Real numeric/closure behavior; literal expectations independent of production."""
import copy
import importlib
import numpy as np
import pytest
import torch


def audit():
    try:
        return importlib.import_module('experiments.ppo_advantage_distribution_audit_20261009')
    except ModuleNotFoundError:
        pytest.fail('Missing read-only numeric audit implementation')


def record(n=60):
    rewards=[0.]*(n-2)+[-1.,-2.]
    return dict(instance_id='train-60-000',scale=n,complete=True,actor_equal=True,
        rewards=rewards,dones=[False]*(n-1)+[True],returns=torch.tensor([-3.]*(n-1)+[-2.]),
        old_values=torch.full((n,),-4.),features=torch.zeros((n,3)),
        actions=[(0,i) for i in range(n)],max_finish_min=500.,total_tardiness_min=3.*1791.9045708233343)


def test_mc_and_lambda1_remaining_not_prefix_or_total_every_step():
    a=audit().numeric_path(record())
    assert a['rows'][-2]['mc_return']==-3.
    assert a['rows'][-1]['mc_return']==-2.
    assert a['rows'][-2]['mc_advantage']==1.
    assert a['rows'][-1]['mc_advantage']==2.
    assert a['rows'][-2]['gae95']==pytest.approx(.9)
    assert a['rows'][-1]['gae95']==2.


@pytest.mark.parametrize('field,value',[
    ('complete',False),('actor_equal',False),('instance_id','validation-60-000'),
    ('scale',40),('max_finish_min',720.1),('total_tardiness_min',1.),
    ('rewards',[0.]*60),('dones',[False]*60),('actions',[(0,0)]*60),
    ('old_values',torch.full((60,),float('nan'))),('returns',torch.zeros(60)),
    ('features',torch.full((60,3),float('inf')))])
def test_rejects_foreign_partial_nonfinite_or_inconsistent_path(field,value):
    row=record();row[field]=value
    with pytest.raises(ValueError):audit().numeric_path(row)


def test_global_whitening_changes_between_day_signs_and_decomposes_variance():
    rows=[dict(instance_id='a',rows=[{'mc_advantage':1.},{'mc_advantage':3.}]),
          dict(instance_id='b',rows=[{'mc_advantage':5.},{'mc_advantage':7.}])]
    s=audit().advantage_pool(rows)
    assert s['mean']==4.
    assert s['variance']==5.
    assert s['between_day_variance']==4.
    assert s['within_day_variance']==1.
    assert s['between_day_share']==.8
    assert s['raw_to_global_sign_flip_fraction']==.5
    assert s['global_to_day_sign_flip_fraction']==.5


def test_constant_advantage_whitens_zero_without_nonfinite_share():
    s=audit().advantage_pool([dict(instance_id='a',rows=[{'mc_advantage':2.}]*4)])
    assert s['variance']==0.
    assert s['between_day_share']==0.
    assert s['global_positive_fraction']==0.


@pytest.mark.parametrize('rows',[[],[dict(instance_id='a',rows=[])],
    [dict(instance_id='a',rows=[{'mc_advantage':float('nan')}])],
    [dict(instance_id='a',rows=[{'mc_advantage':1.}])]*2])
def test_pool_rejects_empty_duplicate_or_nonfinite(rows):
    with pytest.raises(ValueError):audit().advantage_pool(rows)


def ready():
    return dict(status='numeric_complete',paths_completed=12,states_completed=960,
        safety_verified=True,weights_unchanged=True,formal_data_modified=False,
        sampling_calls=0,optimization_calls=0,model_forward_calls=0)


def test_pending_coordinator_cannot_publish_aggregate():
    x=ready();x['aggregate']={'misleading':True}
    r=audit().complete_gate(x,owner_exited=True,coordinator_exited=False,closed=True,locks_clear=True,elapsed=100)
    assert not r['complete'] and 'aggregate' not in r


@pytest.mark.parametrize('field,value',[('paths_completed',11),('states_completed',959),
    ('safety_verified',False),('weights_unchanged',False),('formal_data_modified',True),
    ('sampling_calls',1),('optimization_calls',1),('model_forward_calls',1)])
def test_complete_gate_rejects_incomplete_or_unsafe(field,value):
    x=ready();x[field]=value
    r=audit().complete_gate(x,owner_exited=True,coordinator_exited=True,closed=True,locks_clear=True,elapsed=100)
    assert not r['complete']


@pytest.mark.parametrize('kwargs',[dict(owner_exited=False),dict(coordinator_exited=False),
    dict(closed=False),dict(locks_clear=False),dict(elapsed=5400),dict(elapsed=float('nan'))])
def test_complete_gate_requires_real_exits_clear_locks_and_unexceeded_budget(kwargs):
    args=dict(owner_exited=True,coordinator_exited=True,closed=True,locks_clear=True,elapsed=100);args.update(kwargs)
    assert not audit().complete_gate(ready(),**args)['complete']


def test_root_elapsed_cannot_hide_waiting_or_extend_night():
    m=audit()
    assert m.accounted_elapsed(10,20,now=1791510030)==35.
    with pytest.raises(TimeoutError):m.accounted_elapsed(1,2,now=1791515400)
    with pytest.raises(TimeoutError):m.accounted_elapsed(1,2,now=1791528540)


@pytest.mark.parametrize('gate',[{'source_hashes':{'x':'old'},'exit_code':0},
    {'source_hashes':{'x':'new'},'exit_code':1},
    {'source_hashes':{'x':'new'},'critical':0,'important':1},
    {'source_hashes':{'x':'new'},'critical':1,'important':0}])
def test_current_gate_rejects_foreign_sources_failure_or_review_issues(tmp_path,gate):
    import json
    p=tmp_path/'gate.json';p.write_text(json.dumps(gate))
    with pytest.raises(ValueError):audit().require_gate(p,{'x':'new'},review='critical' in gate)


def test_current_gate_accepts_clean_source_bound_target_and_review(tmp_path):
    import json
    p=tmp_path/'gate.json';p.write_text(json.dumps(dict(source_hashes={'x':'new'},source_after={'x':'new'},exit_code=0,
        actual_returncode=0,launcher_returncode=0,owner_exited=True,descendants_exited=True,
        timed_out=False,descendant_cleanup_required=False)))
    assert audit().require_gate(p,{'x':'new'})['exit_code']==0
    p.write_text(json.dumps(dict(source_hashes={'x':'new'},critical=0,important=0)))
    assert audit().require_gate(p,{'x':'new'},review=True)['important']==0


@pytest.mark.parametrize('field,value',[('source_after',{}),('actual_returncode',1),('launcher_returncode',1),
    ('owner_exited',False),('descendants_exited',False),('timed_out',True),('descendant_cleanup_required',True)])
def test_targeted_gate_rejects_missing_real_exit_or_dirty_source(tmp_path,field,value):
    import json
    row=dict(source_hashes={'x':'new'},source_after={'x':'new'},exit_code=0,
        actual_returncode=0,launcher_returncode=0,owner_exited=True,descendants_exited=True,
        timed_out=False,descendant_cleanup_required=False);row[field]=value
    p=tmp_path/'gate.json';p.write_text(json.dumps(row))
    with pytest.raises(ValueError):audit().require_gate(p,{'x':'new'})


def test_prior_scope_includes_sealed_control_and_snapshots_not_test_tmp(tmp_path):
    m=audit();paths=['results/old/summary.json','checkpoints/old/model.pt','snapshots/old/source_before.json',
        'diagnostics/old/compute_budget.json','diagnostics/old/实施记录.md','diagnostics/old/coordinator.py',
        'diagnostics/old/full_tmp/transient.json','diagnostics/'+m.RUN+'/compute_budget.json']
    for name in paths:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('original',encoding='utf-8')
    actual={p.relative_to(tmp_path).as_posix() for p in m.prior_paths(tmp_path)}
    assert actual==set(paths[:6])


def test_baseline_comparison_rejects_old_artifact_change():
    m=audit();base=dict(source={'x':'1'},protected={'parent':'same'},prior={'old':'original'})
    changed=copy.deepcopy(base);changed['prior']['old']='changed'
    with pytest.raises(ValueError):m.require_baseline(base,changed)
    assert m.require_baseline(base,copy.deepcopy(base)) is True
