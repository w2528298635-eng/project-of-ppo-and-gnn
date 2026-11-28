"""Review regressions exercise the real coordinator/finalize paths, not writer aliases."""
import copy
import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from experiments.critic_probe.runner import save_probe_checkpoint
from experiments.critic_probe.trajectory import sha
from experiments.ppo_update_attribution import lifecycle as l
from experiments.ppo_update_attribution.runner import json_native

def coordinator():
    path=Path(l.__file__).resolve().parents[2]/'diagnostics'/l.RUN/'coordinator.py'
    spec=importlib.util.spec_from_file_location('attribution_coordinator_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def budget(d,*,owner=None,elapsed=100,epoch=l.EPOCH):
    d.mkdir(parents=True,exist_ok=True)
    row=dict(stage=l.RUN,epoch=epoch,deadline=epoch+l.LIMIT,limit_seconds=l.LIMIT,gate_cap_seconds=7200,
      reserve_seconds=1800,elapsed_seconds=elapsed,session_start_utc=epoch,sessions=1,owner_pid=owner,complete=False)
    l.publish_json(d/'budget.json',row);return row

@pytest.mark.parametrize('kind',['foreign_budget','terminal_summary','existing_results'])
def test_coordinator_rejection_preserves_unacquired_artifacts(tmp_path,monkeypatch,kind):
    d=l.diagnostics(tmp_path);budget(d,owner=999 if kind=='foreign_budget' else None)
    r=tmp_path/'results'/l.RUN
    if kind!='foreign_budget':
        r.mkdir(parents=True);(r/'summary.json').write_text('{"status":"old terminal","complete":false}')
    (d/'failure.json').write_text('{"foreign":"preserve"}')
    before_failure=(d/'failure.json').read_bytes()
    before_budget=(d/'budget.json').read_bytes();before_summary=(r/'summary.json').read_bytes() if r.exists() else None
    c=coordinator();monkeypatch.setattr(c,'__file__',str(d/'coordinator.py'))
    assert c.main()==1
    if kind=='foreign_budget':assert (d/'budget.json').read_bytes()==before_budget
    if before_summary:assert (r/'summary.json').read_bytes()==before_summary
    assert (d/'failure.json').read_bytes()==before_failure

def exit_info():
    return dict(owner_pid=12,owner_exited=True,descendants_exited=True,timed_out=False,
      descendant_cleanup_required=False,actual_returncode=0,launcher_returncode=0,returncode=0)

def ready(tmp_path,monkeypatch,*,ahead=0):
    clock=[1000.];monkeypatch.setattr(l.time,'time',lambda:clock[0])
    d=l.diagnostics(tmp_path);b=budget(d,elapsed=900.+ahead,epoch=100.)
    b['session_start_utc']=None;l.publish_json(d/'budget.json',b)
    r=tmp_path/'results'/l.RUN;r.mkdir(parents=True)
    for p in l.source_paths(tmp_path):p.parent.mkdir(parents=True,exist_ok=True);p.write_text('frozen source')
    old=tmp_path/'old-control.json';old.write_text('protected original')
    def snapshot(root):return dict(source=l.hashes(l.source_paths(root)),protected={'control':sha(old)},prior={'control':sha(old)}),.1
    monkeypatch.setattr(l,'capture_baseline',snapshot)
    baseline,_=snapshot(tmp_path)
    for name in ('pre_full_baseline','post_full_baseline','post_worker_baseline'):l.publish_json(d/(name+'.json'),baseline)
    l.publish_json(d/'coordinator_session.json',dict(session_id=55,actual_pid=99))
    l.publish_json(d/'coordinator_terminal.json',dict(pid=99,returncode=0))
    l.publish_json(d/'owner_exit.json',exit_info());l.publish_json(d/'full_gate.json',exit_info())
    l.publish_json(d/'source_gate.json',l.hashes(l.source_paths(tmp_path)))
    panel_days=(('60_0','60_1','80_0','100_0'),('60_2','80_1','80_2','100_1'),('60_3','80_3','100_2','100_3'))
    plans=[tuple(x for x in ids for _ in range(4)) for ids in panel_days];seals=[]
    for panel,plan in enumerate(plans):
        rows=[];changes=[];paths=[]
        for trajectory,day in enumerate(plan):
            n=int(day.split('_')[0]);paths.append(dict(instance_id=day,complete=True,makespan=600.,total_tardiness=0.))
            for step in range(n):
                i=len(rows);q=step*4//n
                rows.append(dict(index=i,panel=panel,day=day,trajectory=trajectory,step=step,scale=n,
                    progress_quartile=q,reward=0.,mc=0.,old_value=0.,raw_advantage=0.,white_advantage=0.,done=step==n-1,
                    action=[0,0],mask_sha256='f'*64))
                changes.append(dict(index=i,day=day,progress_quartile=q,kl_initial_to_final=0.,task_flip=False,vehicle_flip=False,
                    initial_action_probability=.5,final_action_probability=.5,action_support_sha256='f'*64))
        row=dict(panel=panel,complete=True,paths_completed=16,states_completed=len(rows),rows=rows,paths=paths,
           advantages={'between_day_fraction':None},trace=dict(distribution_changes=changes,day_gradients={},stats={},
           first_executed=None,trigger=None,unique_progress=[0]*4,total_progress=[0]*4),initial_same_bc=True,fresh_adam=True)
        path=tmp_path/'checkpoints'/l.RUN/f'panel-{panel}.pt'
        digest=__import__('hashlib').sha256(json.dumps(json_native(row),sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        pointer_sha=save_probe_checkpoint(path,dict(panel=panel,model_state={f'w{i}':torch.tensor([float(i)]) for i in range(66)},
           resume_authorized=False,panel_payload_sha256=digest))
        pointer=torch.load(path,map_location='cpu',weights_only=False)
        row['final']=dict(path=str(path),finite=True,tensor_count=66,pointer_sha256=pointer_sha,generation_sha256=pointer['sha256'])
        l.publish_json(r/f'panel-{panel}.json',row);seals.append(dict(panel=panel,sha256=sha(r/f'panel-{panel}.json')))
    ids=[f'{n}_{i}' for n in (60,80,100) for i in range(4)]
    l.publish_json(d/'input_gate.json',dict(input_hashes={str(old):sha(old)},training_ids=ids,panels=plans))
    l.publish_json(r/'summary.json',dict(status='pending_coordinator_exit',complete=False,safety_verified=True,
       formal_data_modified=False,report_seals=seals,panels_completed=3))
    return d,r,old,clock

def finish(root,*,reserve=20):return l.finalize(root,observed_session=55,observed_pid=99,observed_returncode=0,extra_reserve=reserve)

def test_real_three_panel_successful_finalization(tmp_path,monkeypatch):
    d,r,old,clock=ready(tmp_path,monkeypatch)
    assert finish(tmp_path)['complete'] is True
    s=l.read(r/'summary.json');b=l.read(d/'budget.json')
    assert all(s[x] is True for x in ('complete','training_complete','safety_verified','owner_exit_verified','coordinator_exit_verified'))
    assert b['complete'] is True and b['session_start_utc'] is None and len(s['aggregate']['panels'])==3

def test_protected_mutation_after_worker_snapshot_rejected(tmp_path,monkeypatch):
    d,r,old,clock=ready(tmp_path,monkeypatch);old.write_text('late corruption')
    # Selected input evidence is updated to isolate the missing current protected/prior check.
    g=l.read(d/'input_gate.json');g['input_hashes'][str(old)]=sha(old);l.publish_json(d/'input_gate.json',g)
    with pytest.raises(ValueError):finish(tmp_path)
    assert l.read(r/'summary.json')['complete'] is False

@pytest.mark.parametrize('kind',['statistics','day','support','pointer'])
def test_report_and_checkpoint_mutations_rejected(tmp_path,monkeypatch,kind):
    d,r,old,clock=ready(tmp_path,monkeypatch);p=r/'panel-0.json';row=l.read(p)
    if kind=='statistics':row['advantages']['between_day_fraction']=.9
    if kind=='day':
        for x in row['rows']:x['day']='foreign_'+x['day']
    if kind=='support':row['trace']['distribution_changes'][0]['action_support_sha256']='e'*64
    if kind=='pointer':row['final']['pointer_sha256']='e'*64
    l.publish_json(p,row)
    with pytest.raises(ValueError):finish(tmp_path)
    assert l.read(r/'summary.json')['complete'] is False

def test_report_reseal_cannot_bypass_frozen_panel_or_checkpoint_payload(tmp_path,monkeypatch):
    d,r,old,clock=ready(tmp_path,monkeypatch);p=r/'panel-0.json';row=l.read(p)
    row['advantages']['between_day_fraction']=.8;l.publish_json(p,row)
    s=l.read(r/'summary.json');s['report_seals'][0]['sha256']=sha(p);l.publish_json(r/'summary.json',s)
    with pytest.raises(ValueError):finish(tmp_path)

@pytest.mark.parametrize('target',['budget','summary'])
def test_delayed_terminal_write_revokes_complete(tmp_path,monkeypatch,target):
    d,r,old,clock=ready(tmp_path,monkeypatch);original=l.publish_json;delayed=[False]
    def write(path,row):
        original(path,row)
        if Path(path)==(d/'budget.json' if target=='budget' else r/'summary.json') and not delayed[0]:
            clock[0]=14501.;delayed[0]=True
    monkeypatch.setattr(l,'publish_json',write)
    with pytest.raises(TimeoutError):finish(tmp_path)
    assert l.read(r/'summary.json')['complete'] is False

def test_injected_budget_io_failure_never_leaves_complete(tmp_path,monkeypatch):
    d,r,old,clock=ready(tmp_path,monkeypatch);original=l.publish_json;calls=[0]
    def write(path,row):
        if Path(path)==d/'budget.json':
            calls[0]+=1
            if calls[0]==2:raise OSError('injected terminal accounting failure')
        original(path,row)
    monkeypatch.setattr(l,'publish_json',write)
    with pytest.raises(OSError):finish(tmp_path)
    assert l.read(r/'summary.json')['complete'] is False

def test_ledger_ahead_wall_keeps_actual_tail_and_reserve_overrun_fails(tmp_path,monkeypatch):
    d,r,old,clock=ready(tmp_path,monkeypatch,ahead=1000);original=l.aggregate_reports
    def aggregate(rows):clock[0]+=25;return original(rows)
    monkeypatch.setattr(l,'aggregate_reports',aggregate)
    with pytest.raises(TimeoutError):finish(tmp_path,reserve=20)
    assert l.read(d/'budget.json')['elapsed_seconds']>=1930
    assert l.read(r/'summary.json')['complete'] is False
