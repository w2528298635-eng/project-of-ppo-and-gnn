"""Behavioral contracts for fresh-only two-arm signal comparison."""
import copy
import importlib
from collections import Counter
import json

import pytest
import torch

from tests.day.test_rollout_batch_probe import day as original_day, parent

def day(name='tiny'):
    return original_day(name,n=4)


def probe():
    assert importlib.util.find_spec('experiments.ppo_progress_batch_probe_20261009') is not None, 'Two-arm entry missing'
    return importlib.import_module('experiments.ppo_progress_batch_probe_20261009')


def test_four_rollouts_of_same_day_grouped_without_changing_exposure():
    p=probe(); bank=[day(str(i)) for i in range(12)]
    plan=p.episode_plan(bank,81091001)
    assert len(plan)==96 and Counter(plan)==Counter({i:8 for i in range(12)})
    for j in range(0,96,4): assert len(set(plan[j:j+4]))==1
    for j in range(0,96,48): assert set(plan[j:j+48])==set(range(12))
    assert plan==p.episode_plan(bank,81091001)
    with pytest.raises(ValueError): p.episode_plan(bank,61091001)


def test_both_copies_start_identically_and_parent_stays_frozen():
    p=probe(); model,schema=parent(); before=copy.deepcopy(model.state_dict())
    arms=p.make_arms(model,schema)
    assert set(arms)=={'random','progress_balanced'}
    for a in arms.values():
        assert a['optimizer'].state=={} and a['counts']==[0]*12
        assert all(torch.equal(v,before[k]) for k,v in a['model'].state_dict().items())
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())


def test_real_two_arm_block_and_final_checkpoint_identity(tmp_path):
    p=probe(); model,schema=parent(); arms=p.make_arms(model,schema)
    before=copy.deepcopy(model.state_dict()); rng=torch.random.get_rng_state().clone()
    bank=[day(str(i)) for i in range(12)]; indices=tuple(i for i in range(4) for _ in range(4))
    stats=p.train_block(arms,bank,schema,indices,seed=81091001,ordinal=0)
    assert set(stats)==set(arms)
    for n,a in arms.items():
        assert a['counts']==[4]*4+[0]*8 and stats[n]['updates']==1
        assert stats[n]['transitions']==64
    assert torch.equal(rng,torch.random.get_rng_state())
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
    p.publish_pair(tmp_path/'r',tmp_path/'c',arms,1,81091001,{'parent':'fixed'})
    states=p.load_pair(tmp_path/'r',tmp_path/'c',81091001,{'parent':'fixed'})
    assert set(states)==set(arms) and all(s['blocks_completed']==1 for s in states.values())
    with pytest.raises(ValueError): p.publish_pair(tmp_path/'r',tmp_path/'c',arms,1,81091001,{'parent':'fixed'})
    with pytest.raises(ValueError): p.load_pair(tmp_path/'r',tmp_path/'c',81091001,{'parent':'wrong'})


def test_timeout_after_first_arm_restores_both():
    p=probe(); model,schema=parent(); arms=p.make_arms(model,schema)
    weights={n:copy.deepcopy(a['model'].state_dict()) for n,a in arms.items()}
    stop=lambda:sum(arms['random']['counts'])>=16
    bank=[day(str(i)) for i in range(12)]
    assert p.train_block(arms,bank,schema,tuple(i for i in range(4) for _ in range(4)),seed=81091001,ordinal=0,should_stop=stop) is None
    for n,a in arms.items():
        assert a['counts']==[0]*12 and a['optimizer'].state=={}
        assert all(torch.equal(v,weights[n][k]) for k,v in a['model'].state_dict().items())


def test_mixed_or_partial_sampling_group_rejected():
    p=probe(); model,schema=parent(); bank=[day(str(i)) for i in range(12)]
    for indices in ([0,0,0],[0,0,1,1]):
        with pytest.raises(ValueError): p.collect_days(model,bank,schema,indices,seed=81091001,ordinal=0,arm='progress_balanced')


def complete_summary():
    return {'status':'matched_exposure_limit','training_complete':True,'safety_verified':True,'formal_data_modified':False,
        'seeds':[{'seed':81091001,'blocks_completed':6,'arms':{n:{'counts':[8]*12,'validation':{'total_tardiness':9.}} for n in
        ('random','progress_balanced')}}], 'initial':{'validation':{'total_tardiness':10.}}}


@pytest.mark.parametrize('failure',['block','counts','arm','owner','budget','lock','safety','error'])
def test_incomplete_terminal_has_no_positive_comparison(failure):
    p=probe(); row=complete_summary(); kw=dict(terminal=True,budget_closed=True,lock_remaining=False,elapsed_seconds=50.,owner_exited=True,coordinator_exited=True,error=False)
    if failure=='block': row['seeds'][0]['blocks_completed']=5
    if failure=='counts': row['seeds'][0]['arms']['progress_balanced']['counts'][0]=7
    if failure=='arm': row['seeds'][0]['arms'].pop('random')
    if failure=='owner': kw['owner_exited']=False
    if failure=='budget': kw['elapsed_seconds']=10800.
    if failure=='lock': kw['lock_remaining']=True
    if failure=='safety': row['safety_verified']=False
    if failure=='error': kw['error']=True
    final=p.reconcile_summary(row,**kw)
    assert not final['complete'] and 'aggregate' not in final


def test_complete_has_all_arms_not_best():
    p=probe(); final=p.reconcile_summary(complete_summary(),terminal=True,budget_closed=True,lock_remaining=False,elapsed_seconds=50.,owner_exited=True,coordinator_exited=True)
    assert final['complete'] and set(final['aggregate'])==set(p.NAMES)
    assert final['stable_ppo_gain_claim'] is False

def test_final_root_publish_cannot_hide_closed_ledger_waiting(tmp_path,monkeypatch):
    # A tiny supplied elapsed cannot override continuous stage wall time after owner exit.
    from vehicle_task_rl.synthetic.budget import RunBudget
    p=probe(); d=tmp_path/'d'; d.mkdir(); r=tmp_path/'r'
    budget=RunBudget(d/'budget.json',10800)
    row=p.finalize_owner_exit(complete_summary(),budget,r,returncode=0,owner_pid=123,observed_elapsed=20.)
    monkeypatch.setattr(p.time,'time',lambda:1791505920+10801)
    final=p.finalize_coordinator_exit(row,budget,r,d,returncode=0,observed_elapsed=20.)
    assert not final['complete'] and 'aggregate' not in final
    assert budget.state['elapsed_seconds']>=10801 and budget.state['session_start_utc'] is None


def test_screening_requires_both_splits_and_not_single_day_gain():
    p=probe()
    def eval_(values): return {'total_tardiness':sum(values),'days':[{'instance_id':str(i),'total_tardiness':x} for i,x in enumerate(values)]}
    base={'train':eval_([10]*12),'validation':eval_([10]*6)}
    assert p.screening_gate({'train':eval_([9]*12),'validation':eval_([9]*6)},base)['passed']
    assert not p.screening_gate({'train':eval_([11]*12),'validation':eval_([9]*6)},base)['passed']
    assert not p.screening_gate({'train':eval_([9]*12),'validation':eval_([0,10,10,10,10,10])},base)['passed']
    assert not p.screening_gate({'train':eval_([9]*12),'validation':eval_([9.9]*6)},base)['passed']


def test_current_gate_binds_all_new_sources_and_order_protocol(tmp_path):
    p=probe(); source={'entry':'x','kernel':'y','test':'z','coordinator':'w'}
    gate={'source_hashes':source,'seeds':list(p.SEEDS),'limit_seconds':p.LIMIT,'lambdas':p.LAMBDAS,'batch_days':p.BATCHES,
        'baseline_exit_code':0,'targeted_exit_code':0,'full_exit_code':0,'review_critical':0,'review_important':0}
    path=tmp_path/'gate.json'; path.write_text(json.dumps(gate),encoding='utf-8'); p.verify_gate(path,source)
    with pytest.raises(ValueError): p.verify_gate(path,{**source,'kernel':'mutated'})


def coordinator():
    assert importlib.util.find_spec('diagnostics.ppo_progress_batch_probe_20261009.coordinator') is not None, 'Owned coordinator missing'
    return importlib.import_module('diagnostics.ppo_progress_batch_probe_20261009.coordinator')


def test_preparation_owner_required_before_closing(tmp_path):
    from vehicle_task_rl.synthetic.budget import RunBudget
    c=coordinator(); path=tmp_path/'budget.json'; b=RunBudget(path,10800)
    b.begin_session(); b.state['session_owner_pid']=123; b._write()
    with pytest.raises(ValueError): c.close_preparation(path,owner_pid=456)
    assert RunBudget(path,10800).state['session_start_utc'] is not None
    closed=c.close_preparation(path,owner_pid=123)
    assert closed.state['session_start_utc'] is None and closed.state['sessions']==1


def test_night_deadline_is_fixed_and_limits_fresh_work(tmp_path):
    c=coordinator(); p=tmp_path/'night.json'
    p.write_text(json.dumps({'started_utc':1791485340,'deadline_utc':1791528540,'limit_seconds':43200}),encoding='utf-8')
    assert c.night_remaining(p,now=1791528500)==40.
    assert c.night_remaining(p,now=1791528550)==0.
    row=json.loads(p.read_text()); row['deadline_utc']+=1; p.write_text(json.dumps(row))
    with pytest.raises(ValueError): c.night_remaining(p,now=1791528500)


def test_worker_exit_does_not_publish_overall_completion(tmp_path):
    from vehicle_task_rl.synthetic.budget import RunBudget
    p=probe(); budget=RunBudget(tmp_path/'budget.json',10800)
    budget.state['elapsed_seconds']=10.; budget._write()
    result=p.finalize_owner_exit(complete_summary(),budget,tmp_path/'results',returncode=0,owner_pid=123,observed_elapsed=20.)
    assert result['owner_exit_verified'] is True
    assert result['complete'] is False, 'Coordinator has not actually exited yet'
    assert result['assessment']=='pending_coordinator_exit'
    assert 'aggregate' not in result


def test_real_timeout_uses_owned_handle_not_numeric_pid_command(tmp_path,monkeypatch):
    import os
    import subprocess
    import sys
    import time
    import _winapi
    p=probe(); identity=tmp_path/'identity.json'; ack=tmp_path/'ack.json'; token='bound-timeout'
    body="""import json,os,sys,time
from pathlib import Path
identity,ack=map(Path,sys.argv[1:3])
identity.write_text(json.dumps(dict(pid=os.getpid(),launcher_pid=os.getppid(),supervisor_pid=int(sys.argv[3]),token=sys.argv[4])),encoding='utf-8')
deadline=time.monotonic()+8
while not ack.exists() and time.monotonic()<deadline: time.sleep(.02)
if not ack.exists(): sys.exit(2)
time.sleep(20)
"""
    calls=[]
    def numeric_cleanup(*args,**kwargs):
        calls.append(args[0]); raise FileNotFoundError('Numeric PID cleanup forbidden')
    monkeypatch.setattr(subprocess,'run',numeric_cleanup)
    child=subprocess.Popen([sys.executable,'-B','-c',body,str(identity),str(ack),str(os.getpid()),token])
    handle=None
    try:
        deadline=time.monotonic()+8
        while not identity.exists() and time.monotonic()<deadline: time.sleep(.02)
        owner=p.read_worker_identity(identity,launcher_pid=child.pid,supervisor_pid=os.getpid(),token=token)
        handle=_winapi.OpenProcess(0x00100001,False,owner)
        result=p.wait_owned_worker(child,identity,ack,token=token,timeout=1.)
        assert result['timed_out'] and result['owner_exited'] and result['returncode']!=0
        assert _winapi.WaitForSingleObject(handle,0)==_winapi.WAIT_OBJECT_0
        assert child.poll() is not None
        assert calls==[], 'No numeric PID cleanup may race with process reuse'
    finally:
        if handle is not None:
            if _winapi.WaitForSingleObject(handle,0)==_winapi.WAIT_TIMEOUT: _winapi.TerminateProcess(handle,1)
            _winapi.CloseHandle(handle)
        if child.poll() is None: child.kill(); child.wait(timeout=5)


@pytest.mark.parametrize('remaining_claim',['supervisor.claim','coordinator.claim',None])
def test_final_coordinator_publication_requires_exit_and_claim_cleanup(tmp_path,remaining_claim,monkeypatch):
    from vehicle_task_rl.synthetic.budget import RunBudget
    p=probe(); diagnostics=tmp_path/'d'; diagnostics.mkdir(); results=tmp_path/'r'
    # Exercise publication inside the historical window, independent of today's date.
    monkeypatch.setattr(p.time,'time',lambda:1791506020.)
    budget=RunBudget(diagnostics/'budget.json',10800)
    row=p.finalize_owner_exit(complete_summary(),budget,results,returncode=0,owner_pid=123,observed_elapsed=20.)
    if remaining_claim: (diagnostics/remaining_claim).write_text('{}')
    final=p.finalize_coordinator_exit(row,budget,results,diagnostics,returncode=0)
    assert final['complete']==(remaining_claim is None)
    assert ('aggregate' in final)==(remaining_claim is None)
    if remaining_claim is None:
        failed=p.finalize_coordinator_exit(final,budget,results,diagnostics,returncode=1)
        assert not failed['complete'] and 'aggregate' not in failed


def test_worker_exit_cannot_leave_a_live_owned_descendant(tmp_path):
    import os,subprocess,sys,time,threading,_winapi
    p=probe(); identity=tmp_path/'identity.json'; ack=tmp_path/'ack.json'; descendant=tmp_path/'descendant.json'; release=tmp_path/'release'; token='owned-descendant'
    body="""import json,os,sys,time,subprocess
from pathlib import Path
identity,ack,descendant=map(Path,sys.argv[1:4])
identity.write_text(json.dumps(dict(pid=os.getpid(),launcher_pid=os.getppid(),supervisor_pid=int(sys.argv[4]),token=sys.argv[5])),encoding='utf-8')
deadline=time.monotonic()+8
while not ack.exists() and time.monotonic()<deadline: time.sleep(.02)
if not ack.exists(): sys.exit(2)
child=subprocess.Popen([sys.executable,'-B','-c','import json,os,sys,time; from pathlib import Path; Path(sys.argv[1]).write_text(json.dumps(dict(pid=os.getpid()))); time.sleep(20)',str(descendant)])
while not descendant.exists(): time.sleep(.02)
deadline=time.monotonic()+8
while not Path(sys.argv[6]).exists() and time.monotonic()<deadline: time.sleep(.02)
if not Path(sys.argv[6]).exists(): sys.exit(3)
sys.exit(0)
"""
    child=subprocess.Popen([sys.executable,'-B','-c',body,str(identity),str(ack),str(descendant),str(os.getpid()),token,str(release)])
    held=[]; errors=[]
    def bind_before_owner_exit():
        try:
            deadline=time.monotonic()+8
            while not descendant.exists() and time.monotonic()<deadline: time.sleep(.02)
            handle=_winapi.OpenProcess(0x00100001,False,json.loads(descendant.read_text())['pid'])
            held.append(handle)
            assert _winapi.WaitForSingleObject(handle,0)==_winapi.WAIT_TIMEOUT
            release.write_text('bound')
        except BaseException as error: errors.append(error)
    observer=threading.Thread(target=bind_before_owner_exit); observer.start()
    try:
        result=p.wait_owned_worker(child,identity,ack,token=token,timeout=8.)
        observer.join(timeout=10)
        assert not errors and held and not observer.is_alive()
        assert result['descendants_exited']
        assert _winapi.WaitForSingleObject(held[0],0)==_winapi.WAIT_OBJECT_0
        if result['descendant_cleanup_required']:
            assert result['returncode']!=0, 'Forced orphan cleanup cannot be clean success'
    finally:
        observer.join(timeout=10)
        for handle in held:
            try:
                if _winapi.WaitForSingleObject(handle,0)==_winapi.WAIT_TIMEOUT: _winapi.TerminateProcess(handle,1)
            finally: _winapi.CloseHandle(handle)
        if child.poll() is None: child.kill(); child.wait(timeout=5)
