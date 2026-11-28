import copy
import importlib
import importlib.util
import time
import pytest
import torch
from tests.day.test_ppo_signal_kernel import fixture, assert_state_equal


def entry():
    name='experiments.ppo_mean_center_gain_20261010'
    assert importlib.util.find_spec(name) is not None,'Owned centering adapter missing'
    return importlib.import_module(name)


def test_two_fresh_arms_only_change_centering_and_preserve_parent():
    m,s,_=fixture(n=4);before=copy.deepcopy(m.state_dict());e=entry()
    arms=e.make_arms(m,s)
    assert set(arms)=={'centered','std_only'}
    for name,arm in arms.items():
        assert_state_equal(before,arm['model'].state_dict());assert arm['optimizer'].state=={}
        p=arm['ppo'];assert p.center is (name=='centered') and p.order_mode=='random'
        assert p.target_kl==.02 and p.epochs==4 and p.minibatch_size==32
        assert p.entropy_coefficient==.01 and p.value_coefficient==.5 and p.max_grad_norm==.5
        assert arm['counts']==[0]*12
    assert_state_equal(before,m.state_dict())


def test_runtime_routes_new_outputs_and_restores_all_bindings_on_exception():
    from experiments import ppo_actor_baseline_gain_20261010 as g
    from experiments import ppo_progress_batch_probe_20261009 as p
    from experiments.ppo_update_attribution import lifecycle as l
    e=entry();before=(g.RUN,g.SEED,g.NAMES,g.make_arms,g.publish_pair,g.load_pair,l.RUN,p.RUN)
    with pytest.raises(RuntimeError):
        with e.runtime():
            assert g.RUN==l.RUN==e.RUN and g.SEED==10091003
            with g.progress_runtime():assert p.RUN==e.RUN and p.make_arms is e.make_arms
            raise RuntimeError('stop')
    assert before==(g.RUN,g.SEED,g.NAMES,g.make_arms,g.publish_pair,g.load_pair,l.RUN,p.RUN)


def proof():
    return dict(worker=dict(owner_pid=13,owner_exited=True,descendants_exited=True,timed_out=False,
        descendant_cleanup_required=False,actual_returncode=0,launcher_returncode=0,returncode=0),
        identity=dict(pid=13,launcher_pid=14,supervisor_pid=12,token='a'*32),ack=dict(pid=13,token='a'*32),
        terminal=dict(pid=12,returncode=0),binding=dict(session_id=10,actual_pid=12))


def test_launch_budget_uses_active_ledger_and_wall_clock():
    e=entry();now=e.EPOCH+1000
    b=dict(epoch=e.EPOCH,deadline=e.DEADLINE,limit_seconds=e.LIMIT,
        elapsed_seconds=1200.,session_start_utc=now-100)
    assert e.launch_allowance(b,now=now)==e.LIMIT-e.RESERVE-1300
    for field,value in [('elapsed_seconds',e.LIMIT-e.RESERVE),('elapsed_seconds',float('nan')),
        ('session_start_utc',float('inf')),('session_start_utc',now+1),('session_start_utc',e.EPOCH-1)]:
        with pytest.raises((ValueError,TimeoutError)):e.launch_allowance(dict(b,**{field:value}),now=now)
    with pytest.raises(TimeoutError):e.launch_allowance(b,now=e.DEADLINE-e.RESERVE)


def test_frozen_protocol_is_in_source_seal(tmp_path,monkeypatch):
    e=entry();monkeypatch.setattr(e.audit,'source_paths',lambda root:[])
    assert tmp_path/'diagnostics'/e.RUN/'protocol_frozen.json' in e.source_paths(tmp_path)


def test_publication_requires_real_exit_binding_coverage_and_closed_original_budget():
    e=entry();b=dict(epoch=e.EPOCH,deadline=e.DEADLINE,limit_seconds=e.LIMIT,elapsed_seconds=1000.,session_start_utc=None,sessions=1)
    s=dict(status='verified_pending_exit',complete=False,training_complete=True,safety_verified=True,blocks_completed=6,
        formal_data_modified=False,seed=e.SEED)
    assert e.publication_gate(s,proof(),b,observed_session=10,observed_pid=12,observed_returncode=0,locks_clear=True,now=e.EPOCH+1000)['complete']
    for field,value in [('blocks_completed',5),('safety_verified',False),('seed',2),('formal_data_modified',True)]:
        bad=dict(s,**{field:value})
        with pytest.raises(ValueError):e.publication_gate(bad,proof(),b,observed_session=10,observed_pid=12,observed_returncode=0,locks_clear=True,now=e.EPOCH+1000)
    for kwargs in [dict(observed_returncode=1),dict(observed_pid=99),dict(locks_clear=False)]:
        kw=dict(observed_session=10,observed_pid=12,observed_returncode=0,locks_clear=True,now=e.EPOCH+1000);kw.update(kwargs)
        with pytest.raises(ValueError):e.publication_gate(s,proof(),b,**kw)
    with pytest.raises((ValueError,TimeoutError)):
        e.publication_gate(s,proof(),dict(b,session_start_utc=e.EPOCH),observed_session=10,observed_pid=12,observed_returncode=0,locks_clear=True,now=e.EPOCH+1000)
    with pytest.raises(TimeoutError):e.publication_gate(s,proof(),b,observed_session=10,observed_pid=12,observed_returncode=0,locks_clear=True,now=e.DEADLINE)


@pytest.mark.parametrize('kind',['ack','launcher','cleanup'])
def test_foreign_or_unclean_owned_exit_cannot_publish(kind):
    e=entry();p=proof()
    if kind=='ack':p['ack']['token']='b'*32
    if kind=='launcher':p['worker']['launcher_returncode']=1
    if kind=='cleanup':p['worker']['descendant_cleanup_required']=True
    s=dict(status='verified_pending_exit',blocks_completed=6,training_complete=True,safety_verified=True,formal_data_modified=False,seed=e.SEED)
    b=dict(epoch=e.EPOCH,deadline=e.DEADLINE,limit_seconds=e.LIMIT,session_start_utc=None,sessions=1,elapsed_seconds=0.)
    with pytest.raises(ValueError):e.publication_gate(s,p,b,observed_session=10,observed_pid=12,observed_returncode=0,locks_clear=True,now=e.EPOCH+1)
