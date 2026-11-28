"""Catch wrong alternative, mismatched prefixes, and unverified publication."""
import copy
import importlib
import importlib.util
import json
import numpy as np
import pytest
import torch


def _audit():
    name='experiments.ppo_action_branch_audit_20261010'
    assert importlib.util.find_spec(name) is not None, 'action branch API missing'
    return importlib.import_module(name)


def test_alternative_excludes_original_and_breaks_tie_in_candidate_order():
    audit=_audit()
    assert audit.alternative_index([9.,8.,8.],0)==1
    assert audit.alternative_index([9.,8.,8.],1)==0
    with pytest.raises(ValueError):audit.alternative_index([1.],0)
    with pytest.raises(ValueError):audit.alternative_index([1.,float('nan')],0)
    with pytest.raises(ValueError):audit.alternative_index([1.,2.],True)


def test_signal_comparison_keeps_ties_separate_not_automatic_agreement():
    audit=_audit()
    rows=[{'adv_oldv':1.,'adv_zero':-1.,'paired_return_delta':2.},
          {'adv_oldv':-1.,'adv_zero':1.,'paired_return_delta':2.},
          {'adv_oldv':2.,'adv_zero':2.,'paired_return_delta':0.}]
    got=audit.signal_summary(rows)
    assert got['non_tie_pairs']==2 and got['tie_pairs']==1
    assert got['oldv_agreement_count']==1 and got['zero_agreement_count']==1
    assert got['oldv_agreement_fraction']==.5
    assert got['cause_proven'] is False


def test_real_pair_common_prefix_complete_rewards_and_model_rng_unchanged(tmp_path):
    audit=_audit()
    from tests.day.test_ppo_signal_kernel import fixture,day
    from experiments.tiny_overfit_probe_20261006 import new_env
    from vehicle_task_rl.graph.state_graph import build_state_graph
    from experiments.critic_probe.trajectory import REWARD_SCALE
    model,schema,_=fixture(n=4);d=day('train-mini',4)
    prefix=[(0,0)];env=new_env();obs=env.reset(d)
    obs,_,_,_=env.step(0)
    graph=build_state_graph(d,obs,schema,5,action_time_features=True)
    with torch.no_grad():v=float(model(graph)[1])
    weights=copy.deepcopy(model.state_dict());rng=torch.get_rng_state().clone()
    row=audit.branch_pair(model,d,schema,prefix,(1,1),step=1,cached_mc=-1.,cached_value=v,adv_oldv=1.,adv_zero=-1.)
    assert row['step']==1 and row['original_action']==[1,1]
    assert row['alternative_action']!=row['original_action']
    for b in (row['original'],row['alternative']):
        assert b['actions'][:1]==[[0,0]] and b['complete'] is True
        assert sorted(a[1] for a in b['actions'])==[0,1,2,3]
        assert -b['total_reward']*REWARD_SCALE==pytest.approx(b['total_tardiness'])
        assert b['makespan']<=720
    assert row['paired_return_delta']==pytest.approx(row['original']['suffix_return']-row['alternative']['suffix_return'])
    assert all(torch.equal(weights[k],v) for k,v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
    assert torch.equal(rng,torch.get_rng_state()) and prefix==[(0,0)]
    json.dumps(row,allow_nan=False)
    audit.atomic_json(tmp_path/'pair-00.json',row)
    assert audit.read_receipt_rows(tmp_path,{'files':{'pair-00.json':audit.sha(tmp_path/'pair-00.json')}})==[row]


def test_bad_prefix_and_cached_value_rejected_not_silently_replaced():
    audit=_audit()
    from tests.day.test_ppo_signal_kernel import fixture,day
    model,schema,_=fixture(n=4);d=day('train-mini',4)
    args=dict(step=1,cached_mc=-1.,cached_value=1e6,adv_oldv=0.,adv_zero=0.)
    with pytest.raises(ValueError):audit.branch_pair(model,d,schema,[(0,0)],(0,1),**args)
    with pytest.raises(ValueError):audit.branch_pair(model,d,schema,[(0,0),(0,0)],(0,1),**args)


def test_deadline_stops_pair_before_returning_partial_result():
    audit=_audit()
    from tests.day.test_ppo_signal_kernel import fixture,day
    model,schema,graph=fixture(n=4);d=day('train-mini',4)
    with torch.no_grad():v=float(model(graph)[1])
    with pytest.raises(TimeoutError):
        audit.branch_pair(model,d,schema,[],(0,0),step=0,cached_mc=0.,cached_value=v,
            adv_oldv=0.,adv_zero=0.,should_stop=lambda:True)


def test_receipt_rejects_tamper_without_replaying_or_inferencing(tmp_path):
    audit=_audit()
    row={'pair':0,'complete':True,'value':1.}
    (tmp_path/'pair-00.json').write_text(json.dumps(row),encoding='utf-8')
    receipt={'files':{'pair-00.json':audit.sha(tmp_path/'pair-00.json')}}
    assert audit.read_receipt_rows(tmp_path,receipt)==[row]
    (tmp_path/'pair-00.json').write_text('{}',encoding='utf-8')
    with pytest.raises(ValueError):audit.read_receipt_rows(tmp_path,receipt)
    with pytest.raises(ValueError):audit.read_receipt_rows(tmp_path,{'files':{'../x.json':'0'*64}})


def test_publication_requires_real_exit_binding_closed_budget_and_full_pairs():
    audit=_audit()
    summary=dict(status='verified_pending_exit',pairs_completed=36,branches_completed=72,weights_unchanged=True,
                 safety_verified=True,formal_data_modified=False,receipt_sha256='a'*64)
    clean=dict(owner_pid=20,owner_exited=True,descendants_exited=True,timed_out=False,
        descendant_cleanup_required=False,actual_returncode=0,launcher_returncode=0,returncode=0)
    proof=dict(worker=clean,worker_identity=dict(pid=20,launcher_pid=21,supervisor_pid=10,token='b'*32),
        worker_ack=dict(pid=20,token='b'*32),terminal=dict(pid=10,returncode=0),binding=dict(session_id=99,actual_pid=10))
    budget=dict(epoch=audit.EPOCH,deadline=audit.DEADLINE,limit_seconds=audit.LIMIT,session_start_utc=None,
                elapsed_seconds=100.,sessions=1)
    args=dict(observed_session=99,observed_pid=10,observed_returncode=0,locks_clear=True,now=audit.EPOCH+100.)
    result=audit.publication_gate(summary,proof,budget,**args)
    assert all(result[k] is True for k in ('complete','training_complete','safety_verified','owner_exit_verified','coordinator_exit_verified'))
    for changes in ({'observed_pid':11},{'observed_returncode':1},{'locks_clear':False},{'now':audit.DEADLINE}):
        with pytest.raises((ValueError,TimeoutError)):audit.publication_gate(summary,proof,budget,**{**args,**changes})
    for changes in ({'pairs_completed':35},{'weights_unchanged':False},{'formal_data_modified':True}):
        with pytest.raises(ValueError):audit.publication_gate({**summary,**changes},proof,budget,**args)
    with pytest.raises(ValueError):audit.publication_gate(summary,proof,{**budget,'session_start_utc':audit.EPOCH},**args)
    bad=copy.deepcopy(proof);bad['worker_ack']['token']='c'*32
    with pytest.raises(ValueError):audit.publication_gate(summary,bad,budget,**args)


def test_owned_command_targets_importable_worker_not_main_alias():
    audit=_audit()
    command=audit.worker_command(123,'a'*32)
    assert command[command.index('-m')+1]=='experiments.ppo_action_branch_audit_20261010'
    assert command[-4:]==['--token','a'*32,'--supervisor','123']


def test_existing_run_rejection_does_not_change_output_or_ledger(tmp_path):
    audit=_audit();d=tmp_path/'diagnostics'/audit.RUN;out=tmp_path/'results'/audit.RUN
    d.mkdir(parents=True);out.mkdir(parents=True)
    budget=dict(epoch=audit.EPOCH,deadline=audit.DEADLINE,limit_seconds=audit.LIMIT,
        session_start_utc=audit.EPOCH,sessions=1,owner_pid=None,elapsed_seconds=123.)
    audit.atomic_json(d/'budget.json',budget)
    audit.atomic_json(out/'summary.json',{'status':'complete','complete':True,'aggregate':{'sealed':1}})
    before={p:p.read_bytes() for p in (d/'budget.json',out/'summary.json')}
    with pytest.raises(ValueError):audit.coordinator(tmp_path)
    assert all(p.read_bytes()==raw for p,raw in before.items())
    assert not (d/'coordinator.claim').exists() and not (d/'failure.json').exists()
    with pytest.raises(ValueError):audit.finalize(tmp_path,observed_session=1,observed_pid=2,observed_returncode=0)
    assert all(p.read_bytes()==raw for p,raw in before.items())


def test_exposure_binds_distinct_frozen_days_scales_and_record_order():
    audit=_audit()
    from types import SimpleNamespace
    from vehicle_task_rl.domain import DatasetSplit
    ids=[f'train-{n}-{i:03d}' for n in (60,80,100) for i in range(4)]
    records=[dict(instance_id=name,scale=int(name.split('-')[1])) for name in ids]
    days={r['instance_id']:SimpleNamespace(instance_id=r['instance_id'],n_tasks=r['scale'],split=DatasetSplit.TRAIN) for r in records}
    assert audit.validate_exposure(records,{'training_ids':ids},days)==[(r['instance_id'],s) for r in records for s in (0,r['scale']//2,9*r['scale']//10)]
    for bad in ([records[0]]*12,list(reversed(records)),records[:-1]):
        with pytest.raises(ValueError):audit.validate_exposure(bad,{'training_ids':ids},days)
    with pytest.raises(ValueError):audit.validate_exposure(records,{'training_ids':ids[:8]+ids[:4]},days)
    altered=copy.deepcopy(records);altered[0]['scale']=100
    with pytest.raises(ValueError):audit.validate_exposure(altered,{'training_ids':ids},days)


def test_deadline_after_original_branch_discards_pair_and_restores_mode(monkeypatch):
    audit=_audit()
    from tests.day.test_ppo_signal_kernel import fixture,day
    model,schema,graph=fixture(n=4);d=day('train-mini',4);model.train()
    with torch.no_grad():v=float(model(graph)[1])
    original=audit.continuation;completed=[]
    def finish_then_stop(*args,**kwargs):
        result=original(*args,**kwargs);completed.append(result);return result
    monkeypatch.setattr(audit,'continuation',finish_then_stop)
    with pytest.raises(TimeoutError):audit.branch_pair(model,d,schema,[],(0,0),step=0,cached_mc=0.,cached_value=v,
        adv_oldv=0.,adv_zero=0.,should_stop=lambda:bool(completed))
    assert len(completed)==1 and completed[0]['complete'] is True and model.training is True
