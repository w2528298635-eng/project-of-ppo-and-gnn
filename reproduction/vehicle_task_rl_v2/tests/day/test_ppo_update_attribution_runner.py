import copy
from dataclasses import replace
import json
import numpy as np
import pytest
import torch
from vehicle_task_rl.domain import DatasetSplit
from experiments.ppo_update_attribution import runner as r
from tests.day.test_ppo_signal_kernel import fixture,collect,assert_state_equal

def test_each_panel_fresh_bc_fresh_adam():
    m,s,_=fixture();before=copy.deepcopy(m.state_dict())
    p0=r.fresh_policy(m,s,lambda:False);p1=r.fresh_policy(m,s,lambda:False)
    with torch.no_grad():next(p0.model.parameters()).add_(1)
    assert_state_equal(before,m.state_dict());assert_state_equal(before,p1.model.state_dict())
    assert p0.optimizer.state==p1.optimizer.state=={}
    assert all(p.requires_grad for p in p0.model.parameters())
    assert p0.optimizer.param_groups[0]['lr']==3e-5 and p0.epochs==4 and p0.minibatch_size==32

def test_complete_day_boundaries_and_expected_state_count():
    m,s,_=fixture(n=4);b=collect(m,s,n=4);b.finish(1,1)
    rows=r.buffer_rows(b,panel=0,plan=('a',)*4)
    assert len(rows)==16 and sum(x['done'] for x in rows)==4
    assert [x['trajectory'] for x in rows]==[i for i in range(4) for _ in range(4)]
    assert [x['step'] for x in rows]==list(range(4))*4
    b.entries=b.entries[:-1]
    with pytest.raises(ValueError):r.buffer_rows(b,panel=0,plan=('a',)*4)

def test_val_test_access_rejected():
    m,s,_=fixture();b=collect(m,s);b.finish(1,1)
    b.entries=[replace(e,instance=replace(e.instance,split=DatasetSplit.TEST)) for e in b.entries]
    with pytest.raises(ValueError):r.buffer_rows(b,panel=0,plan=('a',)*4)

def report():
    rows=[]
    for trajectory,n in enumerate([60]*8+[80]*4+[100]*4):
        for step in range(n):
            rows.append(dict(index=len(rows),day=f'd{trajectory//4}',trajectory=trajectory,step=step,scale=n,
               mc=0.,old_value=0.,raw_advantage=0.,white_advantage=0.,done=step==n-1,
               action=[0,0],mask_sha256='f'*64))
    return dict(panel=0,complete=True,paths_completed=16,states_completed=1200,rows=rows,
                trace=dict(distribution_changes=[dict(index=i,day=x['day'],progress_quartile=x['step']*4//x['scale'],
                    action_support_sha256=x['mask_sha256'],initial_action_probability=.5,final_action_probability=.5,
                    kl_initial_to_final=0.) for i,x in enumerate(rows)]),
                final=dict(tensor_count=66,finite=True,pointer_sha256='a'*64,generation_sha256='b'*64))

def test_actual_json_roundtrip_numpy_bool_int_float_and_null(tmp_path):
    data=report();data['complete']=np.bool_(True);data['states_completed']=np.int64(1200)
    data['note']=dict(ratio=None,value=np.float32(.25))
    p=tmp_path/'panel.json';r.write_panel(p,data)
    z=json.loads(p.read_text(encoding='utf-8'))
    assert z['complete'] is True and z['note']==dict(ratio=None,value=.25)
    assert not p.with_suffix('.json.tmp').exists()

@pytest.mark.parametrize('kind',['partial','nan','tensor','row','paths'])
def test_panel_exception_never_commits_partial(tmp_path,kind):
    data=report()
    if kind=='partial':data['complete']=False
    if kind=='nan':data['rows'][0]['mc']=float('nan')
    if kind=='tensor':data['final']['tensor_count']=65
    if kind=='row':data['rows'].pop()
    if kind=='paths':data['paths_completed']=15
    p=tmp_path/'panel.json'
    with pytest.raises((ValueError,FloatingPointError)):r.write_panel(p,data)
    assert not p.exists()

def test_existing_panel_never_overwritten(tmp_path):
    p=tmp_path/'panel.json';r.write_panel(p,report())
    before=p.read_bytes()
    with pytest.raises(FileExistsError):r.write_panel(p,report())
    assert p.read_bytes()==before
