"""Behavioral tests for seed isolation, matched exposure and honest closure."""
import copy
import importlib
from collections import Counter

import pytest
import torch

from vehicle_task_rl.domain import DatasetSplit
from experiments.rollout_batch_probe_20261008 import make_arms
from tests.day.test_rollout_batch_probe import day, parent


def probe():
    return importlib.import_module('experiments.rollout_batch_replicate_20261008')


def test_seeded_plans_have_identical_exposure_but_different_orders():
    # Reusing the old fixed seed or replacement sampling breaks this contract.
    bank=[day(str(i)) for i in range(12)]
    plans=[probe().episode_plan(bank,s) for s in (31081001,41081001,51081001)]
    assert len(set(plans))==3
    for p in plans:
        assert len(p)==96 and Counter(p)==Counter({i:8 for i in range(12)})
        assert all(set(p[j:j+12])==set(range(12)) for j in range(0,96,12))
    assert plans[0]==probe().episode_plan(bank,31081001)
    with pytest.raises(ValueError): probe().episode_plan(bank,1)


def test_different_seed_uses_distinct_rollout_stream_without_changing_old_helper():
    old=importlib.import_module('experiments.rollout_batch_probe_20261008')
    model,schema=parent(); bank=[day(str(i)) for i in range(12)]
    p=probe(); before=old.SEED
    a,rows=p.collect_days(model,bank,schema,[0,1],seed=31081001,ordinal=0)
    state_a=torch.random.get_rng_state().clone()
    b,rows2=p.collect_days(model,bank,schema,[0,1],seed=31081001,ordinal=0)
    assert [r['actions'] for r in rows]==[r['actions'] for r in rows2]
    assert len(a)==4 and [e.done for e in a.entries]==[False,True,False,True]
    p.collect_days(model,bank,schema,[0,1],seed=41081001,ordinal=0)
    assert not torch.equal(state_a,torch.random.get_rng_state())
    assert old.SEED==before
    with pytest.raises(ValueError): p.collect_days(model,bank,schema,[0],seed=1,ordinal=0)


def test_real_paired_block_changes_only_copies_and_preserves_rng():
    model,schema=parent(); before=copy.deepcopy(model.state_dict())
    arms=make_arms(model,schema); rng=torch.random.get_rng_state().clone()
    bank=[day(str(i)) for i in range(12)]
    stats=probe().train_block(arms,bank,schema,tuple(range(12))+tuple(range(4)),seed=31081001,ordinal=0)
    assert stats['four']['updates']==4 and stats['sixteen']['updates']==1
    assert arms['four']['counts']==arms['sixteen']['counts']==[2]*4+[1]*8
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
    assert torch.equal(rng,torch.random.get_rng_state())


def test_mid_block_timeout_rolls_back_both_arms():
    model,schema=parent(); arms=make_arms(model,schema)
    before={n:copy.deepcopy(a['model'].state_dict()) for n,a in arms.items()}
    stop=lambda:sum(arms['four']['counts'])>=4
    bank=[day(str(i)) for i in range(12)]
    assert probe().train_block(arms,bank,schema,tuple(range(12))+tuple(range(4)),seed=41081001,ordinal=0,should_stop=stop) is None
    for n,a in arms.items():
        assert a['counts']==[0]*12 and a['optimizer'].state=={}
        assert all(torch.equal(v,before[n][k]) for k,v in a['model'].state_dict().items())


def test_checkpoints_reject_cross_seed_identity_and_are_immutable(tmp_path):
    p=probe(); model,schema=parent(); arms=make_arms(model,schema)
    p.publish_pair(tmp_path/'r',tmp_path/'c',arms,0,31081001,{'parent':'fixed'})
    states=p.load_pair(tmp_path/'r',tmp_path/'c',31081001,{'parent':'fixed'})
    assert set(states)=={'four','sixteen'}
    with pytest.raises(ValueError): p.load_pair(tmp_path/'r',tmp_path/'c',41081001,{'parent':'fixed'})
    with pytest.raises(ValueError): p.publish_pair(tmp_path/'r',tmp_path/'c',arms,0,31081001,{'parent':'fixed'})


def complete_summary():
    return {'status':'matched_exposure_limit','training_complete':True,'safety_verified':True,
        'formal_data_modified':False,'seeds':[{'seed':seed,'blocks_completed':6,
        'arms':{n:{'counts':[8]*12,'validation':{'total_tardiness':value}} for n,value in [('four',11.),('sixteen',9.)]}}
        for seed in (31081001,41081001,51081001)],'initial':{'validation':{'total_tardiness':10.}}}


@pytest.mark.parametrize('failure',['partial_seed','missing_seed','duplicate_seed','safety','lock','budget','error'])
def test_incomplete_or_unsafe_terminal_never_labels_comparison(failure):
    row=complete_summary(); kw={'terminal':True,'budget_closed':True,'lock_remaining':False,'elapsed_seconds':50.,'error':False,'owner_exited':True}
    if failure=='partial_seed': row['seeds'][1]['blocks_completed']=5
    if failure=='missing_seed': row['seeds'].pop()
    if failure=='duplicate_seed': row['seeds'][1]['seed']=31081001
    if failure=='safety': row['safety_verified']=False
    if failure=='lock': kw['lock_remaining']=True
    if failure=='budget': kw['elapsed_seconds']=10800.
    if failure=='error': kw['error']=True
    final=probe().reconcile_summary(row,**kw)
    assert not final['complete'] and final['assessment']=='rejected_no_comparison'
    assert 'aggregate' not in final


def test_complete_closure_aggregates_all_seeds_not_best():
    final=probe().reconcile_summary(complete_summary(),terminal=True,budget_closed=True,lock_remaining=False,elapsed_seconds=100.,owner_exited=True)
    assert final['complete'] and final['aggregate']['sixteen']['mean_validation_tardiness']==9.
    assert final['aggregate']['sixteen']['seeds_better_than_BC']==3
    assert final['aggregate']['four']['mean_validation_tardiness']==11.
    assert final['stable_ppo_gain_claim'] is False


def test_new_budget_refuses_active_and_never_resets_consumption(tmp_path):
    from vehicle_task_rl.synthetic.budget import RunBudget
    p=probe(); path=tmp_path/'budget.json'
    with pytest.raises(ValueError): p.ready_budget(path)
    b=RunBudget(path,10800); b.state['elapsed_seconds']=120.; b._write()
    assert p.ready_budget(path).elapsed_seconds()==120.
    b.begin_session()
    with pytest.raises(ValueError): p.ready_budget(path)
    b.close_session()


def test_seed_validation_rejects_test_day_before_sampling():
    model,schema=parent()
    with pytest.raises(ValueError): probe().collect_days(model,[day('test',DatasetSplit.TEST)],schema,[0],seed=31081001,ordinal=0)


def test_real_seed_runner_commits_six_pairs_with_final_only_endpoints(tmp_path):
    # Dropping a block, carrying another seed's weights or evaluating a stale pair fails.
    model,schema=parent(); before=copy.deepcopy(model.state_dict())
    bank=[day(str(i)) for i in range(12)]; validation=[day('v',DatasetSplit.VALIDATION)]
    report={'seed':31081001,'blocks_completed':0}; events=[]
    probe().run_seed(model,bank,validation,schema,report,tmp_path/'r',tmp_path/'c',{'id':'fixed'},
        log=lambda event,**fields:events.append((event,fields)),should_stop=lambda:False)
    assert report['blocks_completed']==6 and len(events)==6
    assert all(a['counts']==[8]*12 for a in report['arms'].values())
    assert report['arms']['four']['optimization']['updates']==24
    assert report['arms']['sixteen']['optimization']['updates']==6
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
    assert all(r['complete'] for a in report['arms'].values() for r in a['validation']['days'])


def test_seed_runner_deadline_preserves_last_pair_without_endpoint_label(tmp_path):
    model,schema=parent(); bank=[day(str(i)) for i in range(12)]
    row={'seed':41081001,'blocks_completed':0}
    with pytest.raises(TimeoutError):
        probe().run_seed(model,bank,[day('v',DatasetSplit.VALIDATION)],schema,row,tmp_path/'r',tmp_path/'c',{},
            log=lambda *a,**k:None,should_stop=lambda:row['blocks_completed']>=1)
    assert row['blocks_completed']==1 and 'arms' not in row
    state=probe().load_pair(tmp_path/'r',tmp_path/'c',41081001,{})
    assert sum(state['four']['counts'])==16


def test_owned_meter_includes_startup_and_releases_lock_before_terminal(tmp_path):
    import time
    from vehicle_task_rl.synthetic.budget import RunBudget
    path=tmp_path/'budget.json'; b=RunBudget(path,10800); b.state['elapsed_seconds']=123.; b._write()
    started=time.time()-2
    with probe().MeteredRunLock(tmp_path/'r',path,started) as lock:
        assert lock.meter.elapsed_seconds()>=125.
        assert (tmp_path/'r'/'run.lock').exists()
    assert not (tmp_path/'r'/'run.lock').exists()
    final=probe().close_and_publish(complete_summary(),lock.meter,tmp_path/'r',False)
    assert not final['complete'] and final['ready_for_owner_exit'] and final['elapsed_seconds']>=155.
    assert RunBudget(path,10800).state['session_start_utc'] is None


def test_pending_exit_cannot_publish_aggregate():
    row=probe().reconcile_summary(complete_summary(),terminal=True,budget_closed=True,lock_remaining=False,elapsed_seconds=50.)
    assert not row['complete'] and row['assessment']=='pending_owner_exit'
    assert 'aggregate' not in row


def test_owner_exit_finalizer_accounts_tail_and_rejects_failure(tmp_path):
    from vehicle_task_rl.synthetic.budget import RunBudget
    p=probe(); b=RunBudget(tmp_path/'budget.json',10800); b.state['elapsed_seconds']=100.; b._write()
    row=p.reconcile_summary(complete_summary(),terminal=True,budget_closed=True,lock_remaining=False,elapsed_seconds=100.)
    final=p.finalize_owner_exit(row,b,tmp_path/'r',returncode=0,owner_pid=123,observed_elapsed=120.)
    assert final['complete'] and final['owner_exit_verified']
    assert b.state['elapsed_seconds']>=150.
    failed=p.finalize_owner_exit(row,b,tmp_path/'r',returncode=1,owner_pid=123,observed_elapsed=160.)
    assert not failed['complete'] and 'aggregate' not in failed


def test_foreign_active_meter_cannot_be_closed_by_exit_finalizer(tmp_path):
    from vehicle_task_rl.synthetic.budget import RunBudget
    p=probe(); b=RunBudget(tmp_path/'budget.json',10800); b.begin_session(); b.state['session_owner_pid']=999; b._write()
    row=p.finalize_owner_exit(complete_summary(),b,tmp_path/'r',returncode=1,owner_pid=123,observed_elapsed=120.)
    assert not row['complete'] and b.state['session_start_utc'] is not None


def test_paired_comparison_reports_all_days_and_signed_bc_delta():
    base={'total_tardiness':10.,'days':[{'instance_id':'a','total_tardiness':4.},{'instance_id':'b','total_tardiness':6.}]}
    final={'total_tardiness':9.,'days':[{'instance_id':'a','total_tardiness':2.},{'instance_id':'b','total_tardiness':7.}]}
    row=probe().paired_comparison(final,base)
    assert row=={'win_tie_loss':[1,0,1],'delta_minutes':-1.,'change_percent':-10.}
    with pytest.raises(ValueError): probe().paired_comparison({**final,'days':list(reversed(final['days']))},base)


def test_foreign_active_budget_does_not_leak_owned_lock(tmp_path):
    import time
    from vehicle_task_rl.synthetic.budget import RunBudget
    path=tmp_path/'budget.json'; b=RunBudget(path,10800); b.begin_session()
    with pytest.raises(ValueError):
        with probe().MeteredRunLock(tmp_path/'r',path,time.time()): pass
    assert not (tmp_path/'r'/'run.lock').exists()
    assert RunBudget(path,10800).state['session_start_utc'] is not None


def test_launch_gate_requires_current_sources_and_all_clear_review(tmp_path):
    import json
    path=tmp_path/'gate.json'; source={'module':'abc','test':'def'}
    gate={'source_hashes':source,'baseline_exit_code':0,'targeted_exit_code':0,'full_exit_code':0,
          'review_critical':0,'review_important':0,'seeds':[31081001,41081001,51081001],'limit_seconds':10800}
    path.write_text(json.dumps(gate),encoding='utf-8')
    probe().verify_gate(path,source)
    for field,value in [('source_hashes',{'module':'old'}),('review_important',1),('full_exit_code',1),('seeds',[31081001]),('limit_seconds',7200)]:
        bad={**gate,field:value}; path.write_text(json.dumps(bad),encoding='utf-8')
        with pytest.raises(ValueError): probe().verify_gate(path,source)


def test_worker_identity_is_bound_to_launcher_and_nonce(tmp_path):
    import json
    path=tmp_path/'owner.json'
    row={'pid':321,'launcher_pid':123,'supervisor_pid':456,'token':'owned'}
    path.write_text(json.dumps(row),encoding='utf-8')
    assert probe().read_worker_identity(path,launcher_pid=123,supervisor_pid=456,token='owned')==321
    for key,value in [('launcher_pid',999),('supervisor_pid',999),('token','foreign'),('pid',0)]:
        path.write_text(json.dumps({**row,key:value}),encoding='utf-8')
        with pytest.raises(ValueError): probe().read_worker_identity(path,launcher_pid=123,supervisor_pid=456,token='owned')


@pytest.mark.parametrize('timeout,cleanup_error',[(False,None),(True,None),(True,'unavailable'),(True,'timeout')])
def test_real_venv_worker_exit_and_timeout_are_observed(tmp_path,timeout,cleanup_error,monkeypatch):
    # Killing the venv launcher alone leaves the real Python worker alive.
    import os
    import subprocess
    import sys
    import time
    if os.name!='nt': pytest.skip('Windows venv launcher contract')
    assert callable(getattr(probe(),'wait_owned_worker',None))
    identity=tmp_path/'worker.json'; ack=tmp_path/'ack.json'; token='owned-test'
    body="""import json,os,sys,time
from pathlib import Path
identity,ack=map(Path,sys.argv[1:3])
identity.write_text(json.dumps(dict(pid=os.getpid(),launcher_pid=os.getppid(),supervisor_pid=int(sys.argv[3]),token=sys.argv[4])),encoding='utf-8')
deadline=time.monotonic()+8.
while not ack.exists() and time.monotonic()<deadline: time.sleep(.02)
if not ack.exists(): sys.exit(2)
time.sleep(float(sys.argv[5]))
"""
    child=subprocess.Popen([sys.executable,'-c',body,str(identity),str(ack),str(os.getpid()),token,'20' if timeout else '.05'])
    if cleanup_error:
        def broken_cleanup(*args,**kwargs):
            assert args[0][0]=='taskkill'
            if cleanup_error=='timeout': raise subprocess.TimeoutExpired('taskkill',5.)
            raise FileNotFoundError('taskkill unavailable')
        monkeypatch.setattr(subprocess,'run',broken_cleanup)
    started=time.monotonic()
    try:
        result=probe().wait_owned_worker(child,identity,ack,token=token,timeout=2. if timeout else 8.)
        assert result['owner_pid']!=child.pid and result['owner_exited']
        assert result['timed_out']==timeout and (result['returncode']==0)==(not timeout)
        assert child.poll() is not None and time.monotonic()-started<12.
    finally:
        if child.poll() is None:
            import _winapi
            if identity.exists():
                pid=probe().read_worker_identity(identity,launcher_pid=child.pid,supervisor_pid=os.getpid(),token=token)
                handle=_winapi.OpenProcess(0x00100001,False,pid)
                try:
                    if _winapi.WaitForSingleObject(handle,0)==_winapi.WAIT_TIMEOUT: _winapi.TerminateProcess(handle,1)
                finally: _winapi.CloseHandle(handle)
            child.kill()
            child.wait(timeout=5.)


def test_final_publication_tail_exceeding_allowance_revokes_completion(tmp_path,monkeypatch):
    from vehicle_task_rl.synthetic.budget import RunBudget
    p=probe(); b=RunBudget(tmp_path/'budget.json',10800); b.state['elapsed_seconds']=10750.; b._write()
    ticks=iter([0.,31.]); monkeypatch.setattr(p.time,'perf_counter',lambda:next(ticks))
    row=p.finalize_owner_exit(complete_summary(),b,tmp_path/'r',returncode=0,owner_pid=123,observed_elapsed=10750.)
    assert not row['complete'] and 'aggregate' not in row and b.state['elapsed_seconds']>=10811.
    assert row['terminal_io_seconds']==31.


def test_failed_exit_preserves_trustworthy_partial_reason(tmp_path):
    from vehicle_task_rl.synthetic.budget import RunBudget
    p=probe(); b=RunBudget(tmp_path/'budget.json',10800)
    row=p.finalize_owner_exit({'status':'partial_time_limit','training_complete':False,'seeds':[]},b,tmp_path/'r',
        returncode=1,owner_pid=123,observed_elapsed=100.)
    assert row['status']=='partial_time_limit' and row['owner_returncode']==1 and not row['complete']


def test_launch_failure_accounts_idle_startup_but_never_closes_active_owner(tmp_path):
    from vehicle_task_rl.synthetic.budget import RunBudget
    p=probe(); b=RunBudget(tmp_path/'budget.json',10800); b.state['elapsed_seconds']=100.; b._write()
    row=p.account_launch_failure(b,tmp_path/'r',observed_elapsed=120.,error='Handshake failed',owned_results=True)
    assert b.state['elapsed_seconds']>=150. and not row['complete'] and not row['owner_exit_verified']
    b.begin_session(); b.state['session_owner_pid']=999; b._write()
    before=b.state.copy()
    row=p.account_launch_failure(b,tmp_path/'r',observed_elapsed=200.,error='Unverified active owner',owned_results=True)
    assert b.state==before and not row['complete'] and not row['budget_closed']


def test_parent_refuses_existing_results_before_any_write(tmp_path):
    p=probe(); result=tmp_path/'results'/p.RUN; result.mkdir(parents=True)
    protected=result/'summary.json'; protected.write_bytes(b'{"old":"readonly"}')
    with pytest.raises(ValueError): p.validate_fresh_outputs(tmp_path)
    assert protected.read_bytes()==b'{"old":"readonly"}'


def test_unowned_launch_failure_never_rewrites_existing_summary(tmp_path):
    from vehicle_task_rl.synthetic.budget import RunBudget
    p=probe(); result=tmp_path/'results'; result.mkdir()
    protected=result/'summary.json'; payload=b'{"old":"readonly"}'; protected.write_bytes(payload)
    b=RunBudget(tmp_path/'diagnostics'/'budget.json',10800)
    row=p.account_launch_failure(b,result,observed_elapsed=20.,error='Not fresh')
    assert protected.read_bytes()==payload and not row['complete']
    assert (b.path.parent/'supervisor_failure.json').exists()


def test_parent_refuses_directory_alias_before_any_write(tmp_path):
    import os
    p=probe(); target=tmp_path/'old'; target.mkdir()
    protected=target/'summary.json'; protected.write_bytes(b'{"old":true}')
    link=tmp_path/'results'/p.RUN; link.parent.mkdir()
    try: os.symlink(target,link,target_is_directory=True)
    except OSError: pytest.skip('Directory symlink privilege unavailable')
    with pytest.raises(ValueError): p.validate_fresh_outputs(tmp_path)
    assert protected.read_bytes()==b'{"old":true}'
