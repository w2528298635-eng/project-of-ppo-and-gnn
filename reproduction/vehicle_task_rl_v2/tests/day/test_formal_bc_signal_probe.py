"""Readonly formal-BC signal diagnosis: independent behavioral contracts."""
import importlib
from dataclasses import replace
import numpy as np
import pytest
import torch
from tests.day.test_decision_probe import day
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.graph.state_graph import FeatureSchema, build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from experiments.tiny_overfit_probe_20261006 import new_env


def probe():
    return importlib.import_module('experiments.formal_bc_signal_probe_20261008')


def fixture_model():
    d=day(); schema=FeatureSchema(('货车',),('transport',),{}, {})
    g=build_state_graph(d,new_env().reset(d),schema,5,action_time_features=True)
    m=HeteroActorCritic(g.vehicle_x.shape[1],g.task_x.shape[1],8,1,3)
    for p in m.parameters(): p.data.zero_()
    return d,schema,m


def test_pool_uses_ids_not_outcomes_and_rejects_validation():
    # Picking favorable outcomes or a validation day must violate this contract.
    rows=[replace(day(),instance_id=f'train-{n}-{suffix}',
        tasks=day().tasks*(n//2),initial_empty_min=tuple((0.,)*n for _ in range(2)),
        successor_empty_min=tuple((0.,)*n for _ in range(n)))
        for n in (100,60,80) for suffix in ('001','000')]
    assert [d.instance_id for d in probe().select_days(rows)]==[
        'train-60-000','train-80-000','train-100-000']
    with pytest.raises(ValueError): probe().select_days([replace(rows[0],split=DatasetSplit.VALIDATION),*rows[1:]])
    with pytest.raises(ValueError): probe().select_days(rows+[rows[0]])


def test_candidates_keep_greedy_and_ect_and_deduplicate_roles():
    # Ignoring current vehicle clocks makes ECT choose the busy vehicle incorrectly.
    env=new_env();env.reset(day());env.step(0)
    rows=probe().select_candidates(env,np.array([.9,.1]))
    assert [r['action'] for r in rows]==[[0,1],[1,1]]
    assert 'greedy' in rows[0]['roles']
    assert 'ect' in rows[1]['roles'] and 'least_probability' in rows[1]['roles']
    assert rows[1]['probability']==pytest.approx(.1)
    with pytest.raises(ValueError): probe().select_candidates(env,np.array([.9,float('nan')]))


def test_paired_signal_uses_sample_differences_and_positive_means_improvement():
    # Independent rather than paired standard errors would obscure this constant gain.
    row=probe().compare_samples([10,20,30],[7,17,27],[2,4,6],[4,6,8],.001)
    assert row['mc_improvement_mean_min']==3
    assert row['mc_interval_min']==[3.,3.]
    assert row['gae_improvement_mean_min']==-2
    assert row['gae_interval_min']==[-2.,-2.]
    assert row['signal']=='mc_better_gae_worse'
    assert row['chance_seen_in_16_draws']==pytest.approx(1-.999**16)
    with pytest.raises(ValueError): probe().compare_samples([1],[1,2],[1],[1],.1)


def test_uncertain_pair_is_not_declared_reversed_or_no_better_actions():
    row=probe().compare_samples([0,10],[10,0],[10,0],[0,10],.5)
    assert row['signal']=='uncertain'
    assert row['mc_interval_min'][0]<0<row['mc_interval_min'][1]


def test_formal_trace_is_not_tiny_oracle_and_preserves_model():
    d,schema,m=fixture_model();m.train()
    before={k:v.clone() for k,v in m.state_dict().items()}
    trace=probe().greedy_states(m,d,schema,steps=(0,1))
    assert trace['total_tardiness']==10 and trace['makespan']<=720
    assert [r['completed_steps'] for r in trace['states']]==[0,1]
    assert trace['states'][1]['prefix']==[[0,0]]
    assert m.training and all(torch.equal(v,before[k]) for k,v in m.state_dict().items())
    assert all(p.grad is None for p in m.parameters())


def test_last_state_detects_real_better_alternative_without_weight_or_rng_changes():
    d,schema,m=fixture_model();m.train()
    before={k:v.clone() for k,v in m.state_dict().items()}
    rng=torch.random.get_rng_state().clone()
    row=probe().diagnose_state(m,d,schema,((0,0),),samples=16,seed=812)
    assert row['completed_steps']==1 and row['samples_per_action']==16
    assert row['candidates'][0]['estimate']['mean_min']==10
    assert row['candidates'][1]['estimate']['mean_min']==0
    assert row['comparisons'][0]['mc_improvement_mean_min']==10
    assert row['comparisons'][0]['gae_improvement_mean_min']==10
    assert row['comparisons'][0]['signal']=='mc_and_gae_better'
    assert row['optimality_claim'] is False
    assert torch.equal(rng,torch.random.get_rng_state())
    assert m.training and all(torch.equal(v,before[k]) for k,v in m.state_dict().items())
    assert all(p.grad is None for p in m.parameters())


def test_nonterminal_gae_has_value_bias_while_mc_reports_actual_cost():
    d,schema,m=fixture_model()
    from experiments.critic_probe.trajectory import REWARD_SCALE
    m.critic[-1].bias.data.fill_(-100/REWARD_SCALE)
    row=probe().diagnose_state(m,d,schema,(),samples=16,seed=812)
    for c in row['candidates']:
        e=c['estimate']
        assert e['gae_cost_to_go_mean_min']==pytest.approx(.95*e['mean_min']+5,abs=1e-5)


def test_timeout_discards_incomplete_state_and_nontrain_is_rejected():
    d,schema,m=fixture_model();m.train()
    with pytest.raises(TimeoutError):
        probe().diagnose_state(m,d,schema,(),samples=16,seed=1,should_stop=lambda:True)
    with pytest.raises(ValueError):
        probe().diagnose_state(m,replace(d,split=DatasetSplit.TEST),schema,(),samples=16,seed=1)
    assert m.training


def test_completion_requires_all_states_safe_closure_and_actual_exit():
    # A premature complete label would pass partial or still-running work as success.
    row={'states_completed':9,'target_states':9,'safety_verified':True,
         'weights_unchanged':True,'status':'pending_owner_exit'}
    assert probe().reconcile(row,elapsed=500,budget_closed=True,locks_clear=True,owner_exited=False)['complete'] is False
    assert probe().reconcile(row,elapsed=500,budget_closed=True,locks_clear=True,owner_exited=True)['complete'] is True
    for changed in ({'states_completed':8},{'safety_verified':False},{'status':'failed'}):
        assert probe().reconcile({**row,**changed},elapsed=500,budget_closed=True,locks_clear=True,owner_exited=True)['complete'] is False
    assert probe().reconcile(row,elapsed=3601,budget_closed=True,locks_clear=True,owner_exited=True)['complete'] is False


def test_gate_rejects_failed_or_stale_full_regression(tmp_path):
    # Full success from a different source revision must not authorize sampling.
    import json
    source={'module':'abc','test':'def'}
    for name,row in [('baseline_gate',{'exit_code':0}),('full_gate',{'exit_code':0,'source':source}),
                     ('review_gate',{'critical':0,'important':0,'source':source})]:
        (tmp_path/(name+'.json')).write_text(json.dumps(row))
    probe().verify_gates(tmp_path,source)
    (tmp_path/'full_gate.json').write_text(json.dumps({'exit_code':1,'source':source}))
    with pytest.raises(ValueError): probe().verify_gates(tmp_path,source)
    (tmp_path/'full_gate.json').write_text(json.dumps({'exit_code':0,'source':{'module':'old'}}))
    with pytest.raises(ValueError): probe().verify_gates(tmp_path,source)


def test_owned_failure_closes_meter_and_lock_but_foreign_meter_is_untouched(tmp_path):
    # Uncaught publication failures must not leave our budget active or close another owner.
    import time,json
    from vehicle_task_rl.synthetic.budget import RunBudget
    path=tmp_path/'budget.json';RunBudget(path,3600)._write()
    with pytest.raises(RuntimeError):
        with probe().DiagnosticLock(tmp_path/'results',path,time.time(),time.time()) as lock:
            assert lock.budget.state['session_start_utc'] is not None
            raise RuntimeError('body publication failure')
    assert json.loads(path.read_text())['session_start_utc'] is None
    assert not (tmp_path/'results/run.lock').exists()
    meter=RunBudget(path,3600);meter.begin_session();before=path.read_bytes()
    with pytest.raises(ValueError):
        with probe().DiagnosticLock(tmp_path/'other_results',path,time.time(),time.time()):pass
    assert path.read_bytes()==before and not (tmp_path/'other_results/run.lock').exists()


def test_suffix_mc_subtracts_already_incurred_prefix_cost_and_rejects_bad_metrics(monkeypatch):
    # Treating total final cost as suffix cost would report 30 rather than 20.
    d,schema,m=fixture_model()
    tasks=tuple(replace(d.tasks[0],task_id=str(i)) for i in range(3))
    d=replace(d,tasks=tasks,initial_empty_min=((0.,)*3,)*2,successor_empty_min=((0.,)*3,)*3)
    row=probe().sample_continuation(m,d,schema,((0,0),(0,1)),samples=4,seed=812,first_action=(0,2))
    assert row['mean_min']==20 and row['prefix_incurred_tardiness_min']==10
    assert row['sample_seeds']==[812,813,814,815]
    assert row['max_reward_metrics_error_min']<1e-8
    real=probe().compute_metrics
    monkeypatch.setattr(probe(),'compute_metrics',lambda env:replace(real(env),total_tardiness=real(env).total_tardiness+1))
    with pytest.raises(ValueError,match='reconciliation'):
        probe().sample_continuation(m,d,schema,((0,0),(0,1)),samples=4,seed=812,first_action=(0,2))


def test_begin_write_failure_closes_owned_meter_and_global_deadline_blocks_entry(tmp_path,monkeypatch):
    import time,json
    from vehicle_task_rl.synthetic.budget import RunBudget
    path=tmp_path/'budget.json';RunBudget(path,3600)._write()
    real=RunBudget._write;calls=[]
    def fail_once(meter):
        real(meter);calls.append(1)
        if len(calls)==1:raise OSError('after begin write')
    monkeypatch.setattr(RunBudget,'_write',fail_once)
    with pytest.raises(OSError):
        with probe().DiagnosticLock(tmp_path/'results',path,time.time(),time.time()):pass
    assert json.loads(path.read_text())['session_start_utc'] is None
    assert not (tmp_path/'results/run.lock').exists()
    monkeypatch.setattr(RunBudget,'_write',real)
    with pytest.raises(ValueError):
        with probe().DiagnosticLock(tmp_path/'expired',path,time.time(),time.time()-3601):pass
    assert json.loads(path.read_text())['session_start_utc'] is None
