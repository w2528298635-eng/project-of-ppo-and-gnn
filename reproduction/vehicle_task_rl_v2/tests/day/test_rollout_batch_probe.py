"""Real-behavior contracts for same-BC matched-exposure PPO grouping."""
import copy
import importlib
from collections import Counter
from dataclasses import replace

import pytest
import torch

from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.graph.state_graph import FeatureSchema, build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from experiments.tiny_overfit_probe_20261006 import new_env


def probe():
    return importlib.import_module('experiments.rollout_batch_probe_20261008')


def day(name='two', split=DatasetSplit.TRAIN, n=2):
    tasks=tuple(Task(str(i),str(i),'transport','货车',8,0,0,0,0,5,0,5,10) for i in range(n))
    return DailyInstance(name,split,(Vehicle('a','货车',8,'a'),Vehicle('b','货车',8,'b')),
        tasks,((0.,)*n,)*2,((0.,)*n,)*n,540.)


def parent():
    d=day(); schema=FeatureSchema(('货车',),('transport',),{}, {})
    g=build_state_graph(d,new_env().reset(d),schema,5,action_time_features=True)
    torch.manual_seed(714)
    model=HeteroActorCritic(g.vehicle_x.shape[1],g.task_x.shape[1],8,1,3)
    for p in model.parameters(): p.requires_grad_(False)
    return model,schema


def test_pool_selection_is_order_independent_and_never_accepts_test_days():
    # Outcome-based or input-order selection breaks the literal IDs below.
    train=[day(f'train-{n}-{i}',n=n) for n in (60,80,100) for i in range(5)]
    valid=[day(f'validation-{n}-{i}',DatasetSplit.VALIDATION,n) for n in (60,80,100) for i in range(3)]
    a,b=probe().select_pools(list(reversed(train)),list(reversed(valid)))
    assert [d.instance_id for d in a]==[f'train-{n}-{i}' for n in (60,80,100) for i in range(4)]
    assert [d.instance_id for d in b]==[f'validation-{n}-{i}' for n in (60,80,100) for i in range(2)]
    with pytest.raises(ValueError): probe().select_pools(train,[replace(valid[0],split=DatasetSplit.TEST),*valid[1:]])
    with pytest.raises(ValueError): probe().select_pools(train[:-2],valid)


def test_plan_contains_eight_full_traversals_and_equal_final_exposure():
    # Sampling with replacement, unequal prefixes, or dropping the last block fails.
    bank=[day(str(i)) for i in range(12)]
    plan=probe().episode_plan(bank)
    assert len(plan)==96 and Counter(plan)==Counter({i:8 for i in range(12)})
    assert all(set(plan[s:s+12])==set(range(12)) for s in range(0,96,12))
    assert len(probe().group_plan(plan,4))==24
    assert len(probe().group_plan(plan,16))==6
    assert tuple(x for b in probe().group_plan(plan,4) for x in b)==plan
    assert tuple(x for b in probe().group_plan(plan,16) for x in b)==plan
    with pytest.raises(ValueError): probe().episode_plan([replace(bank[0],split=DatasetSplit.VALIDATION),*bank[1:]])
    with pytest.raises(ValueError): probe().group_plan(plan[:-1],16)


def test_arm_creation_copies_bc_and_unfreezes_only_copies_with_fresh_adam():
    # Accidentally retaining critic-only freeze or sharing optimizer/model breaks this.
    model,schema=parent(); before=copy.deepcopy(model.state_dict())
    arms=probe().make_arms(model,schema)
    for a in arms.values():
        assert all(p.requires_grad for p in a['model'].parameters())
        assert a['optimizer'].state=={}
        assert all(torch.equal(v,before[k]) for k,v in a['model'].state_dict().items())
    assert all(not p.requires_grad for p in model.parameters())
    assert arms['four']['model'] is not arms['sixteen']['model']


def test_collect_days_contains_complete_rewards_and_terminal_boundaries():
    # Partial days or wrong log-probs/reward scale corrupt PPO's learning target.
    model,schema=parent(); arms=probe().make_arms(model,schema); m=arms['four']['model']
    buffer,rows=probe().collect_days(m,[day('a'),day('b')],schema,[0,1],ordinal=0)
    assert len(buffer)==4 and [e.done for e in buffer.entries]==[False,True,False,True]
    assert [e.instance.instance_id for e in buffer.entries]==['a','a','b','b']
    assert all(r['complete'] and len(r['actions'])==2 and r['makespan']<=720 for r in rows)
    assert -sum(e.reward for e in buffer.entries)*probe().REWARD_SCALE==pytest.approx(sum(r['total_tardiness'] for r in rows))
    assert torch.isfinite(torch.tensor([e.old_log_prob for e in buffer.entries])).all()
    with pytest.raises(ValueError): probe().collect_days(m,[replace(day(),split=DatasetSplit.TEST)],schema,[0],ordinal=0)


def test_block_updates_four_times_vs_once_with_matched_days_and_real_policies():
    # A stale/shared buffer or wrong chunk size fails update and exposure reconciliation.
    model,schema=parent(); arms=probe().make_arms(model,schema)
    before=copy.deepcopy(model.state_dict()); rng=torch.random.get_rng_state().clone()
    bank=[day(str(i)) for i in range(12)]; indices=tuple(range(12))+tuple(range(4))
    row=probe().train_block(arms,bank,schema,indices,ordinal=0)
    assert row['four']['updates']==4 and row['sixteen']['updates']==1
    assert row['four']['transitions']==row['sixteen']['transitions']==32
    assert arms['four']['counts']==arms['sixteen']['counts']==[2]*4+[1]*8
    assert all(r['optimized_transitions']>0 for arm in row.values() for r in arm['optimization'])
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
    assert torch.equal(rng,torch.random.get_rng_state())


def test_mid_block_deadline_rolls_back_both_weights_adam_and_exposure():
    # Returning an unmatched partial arm or keeping its Adam moments breaks equality.
    model,schema=parent(); arms=probe().make_arms(model,schema)
    before={n:copy.deepcopy(a['model'].state_dict()) for n,a in arms.items()}
    bank=[day(str(i)) for i in range(12)]
    stop=lambda:sum(arms['four']['counts'])>=4
    assert probe().train_block(arms,bank,schema,tuple(range(12))+tuple(range(4)),ordinal=0,should_stop=stop) is None
    for n,a in arms.items():
        assert a['counts']==[0]*12 and a['optimizer'].state=={}
        assert all(torch.equal(v,before[n][k]) for k,v in a['model'].state_dict().items())
        assert all(p.grad is None for p in a['model'].parameters())


def test_partial_or_unchanged_bc_cannot_be_reported_as_ppo_gain():
    # Endpoint comparison must not turn partial exposure or BC fallback into success.
    assert probe().assess(complete=False,initial=100,final={'four':80,'sixteen':70})=='partial_no_comparison'
    assert probe().assess(complete=True,initial=100,final={'four':110,'sixteen':100})=='no_ppo_gain'
    assert probe().assess(complete=True,initial=100,final={'four':95,'sixteen':90})=='sixteen_lower_single_seed'


def test_paired_publication_is_immutable_hash_checked_and_rejects_foreign_metadata(tmp_path):
    # A pointer/path escape or one-arm publication must not masquerade as a pair.
    model,schema=parent(); arms=probe().make_arms(model,schema)
    identity={'parent_hash':'a'*64,'protocol_hash':'b'*64}
    result,tmp=tmp_path/'results',tmp_path/'checkpoints'
    probe().publish_pair(result,tmp,arms,0,identity)
    states=probe().load_pair(result,tmp,identity)
    assert set(states)=={'four','sixteen'}
    assert all(s['blocks_completed']==0 and s['counts']==[0]*12 for s in states.values())
    assert all(torch.equal(v,model.state_dict()[k]) for s in states.values() for k,v in s['model_state'].items())
    with pytest.raises(ValueError): probe().publish_pair(result,tmp,arms,0,identity)
    with pytest.raises(ValueError): probe().load_pair(result,tmp,{**identity,'parent_hash':'c'*64})
    import json
    manifest=json.loads((result/'pair_commit.json').read_text())
    manifest['pointers']['four']['file']='../foreign.pt'
    (result/'pair_commit.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError): probe().load_pair(result,tmp,identity)


def test_launch_budget_cannot_reset_missing_active_or_exhausted_state(tmp_path):
    # Startup must never turn testing's consumed budget into a fresh training allowance.
    from vehicle_task_rl.synthetic.budget import RunBudget
    path=tmp_path/'compute_budget.json'
    with pytest.raises(ValueError): probe().ready_budget(path)
    b=RunBudget(path,7200); b.begin_session()
    with pytest.raises(ValueError): probe().ready_budget(path)
    b.close_session(); b.state['elapsed_seconds']=1800; b._write()
    restored=probe().ready_budget(path)
    assert restored.elapsed_seconds()==1800 and restored.state['sessions']==1
    b.state['elapsed_seconds']=7190; b._write()
    with pytest.raises(ValueError): probe().ready_budget(path)


def test_greedy_evaluation_is_readonly_and_never_reads_test_days():
    # Evaluating a different mode/seed or accepting test input violates the frozen comparison.
    m,schema=parent()
    for p in m.parameters(): p.data.zero_()
    before=copy.deepcopy(m.state_dict()); rng=torch.random.get_rng_state().clone()
    m.train(); row=probe().evaluate_model(m,[day()],schema)
    assert row['total_tardiness']==10 and row['days'][0]['makespan']==20
    assert m.training and torch.equal(rng,torch.random.get_rng_state())
    assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items())
    with pytest.raises(ValueError): probe().evaluate_model(m,[day(split=DatasetSplit.TEST)],schema)
    with pytest.raises(TimeoutError): probe().evaluate_model(m,[day()],schema,should_stop=lambda:True)


def test_ect_evaluation_completes_real_days_with_the_same_horizon_guard():
    # Comparing an unprotected or partial heuristic would inflate the model's gain.
    row=probe().evaluate_ect([day()])
    assert row['total_tardiness']==0 and row['days'][0]['makespan']==10
    assert row['days'][0]['complete'] and len(row['days'][0]['actions'])==2
    with pytest.raises(TimeoutError): probe().evaluate_ect([day()],should_stop=lambda:True)


def terminal_example():
    return {'status':'matched_exposure_limit','training_complete':True,
            'blocks_completed':6,'target_blocks':6,'safety_verified':True,
            'formal_data_modified':False,'initial':{'validation':{'total_tardiness':100}},
            'arms':{n:{'counts':[8]*12,'validation':{'total_tardiness':v}}
                    for n,v in (('four',95),('sixteen',90))},
            'assessment':'sixteen_lower_single_seed'}


@pytest.mark.parametrize('change', [
    {'safety_verified':False}, {'formal_data_modified':True},
    {'blocks_completed':5}, {'training_complete':False},
    {'budget_closed':False}, {'lock_remaining':True},
    {'elapsed_seconds':7200}, {'error':True}, {'terminal':False},
])
def test_rejected_or_pending_closure_cannot_keep_a_winner(change):
    # An attractive raw endpoint must never survive a failed publication gate.
    data=terminal_example()
    flags={'terminal':True,'budget_closed':True,'lock_remaining':False,
           'elapsed_seconds':2000,'error':False}
    for key,value in change.items():
        (flags if key in flags else data)[key]=value
    row=probe().reconcile_summary(data,**flags)
    assert row['complete'] is False
    assert row['assessment'] in ('pending_closure','rejected_no_comparison')
    assert row['arms']['sixteen']['validation']['total_tardiness']==90
    assert data['assessment']=='sixteen_lower_single_seed'  # No mutation of raw evidence.


def test_terminal_assessment_requires_matching_endpoint_exposure():
    data=terminal_example()
    flags=dict(terminal=True,budget_closed=True,lock_remaining=False,elapsed_seconds=2000)
    assert probe().reconcile_summary(data,**flags)['assessment']=='sixteen_lower_single_seed'
    data['arms']['sixteen']['counts'][0]=7
    assert probe().reconcile_summary(data,**flags)['assessment']=='rejected_no_comparison'


def test_metered_lock_counts_startup_and_does_not_close_budget_at_release(tmp_path):
    # Account from pre-import entry, preserve prep consumption, include lock release.
    import time
    from vehicle_task_rl.synthetic.budget import RunBudget
    path=tmp_path/'budget.json'; b=RunBudget(path,7200)
    b.state['elapsed_seconds']=1800; b._write()
    started=time.time()-3
    with probe().MeteredRunLock(tmp_path/'results',path,started) as lock:
        meter=lock.meter
        assert meter.state['session_start_utc']==started
        assert meter.elapsed_seconds()>=1803
        assert (tmp_path/'results/run.lock').exists()
    assert lock.closure_error is None
    assert meter.state['session_start_utc']==started
    assert not (tmp_path/'results/run.lock').exists()
    meter.close_session()
    assert RunBudget(path,7200).state['elapsed_seconds']>=1803


def test_terminal_publication_charges_tail_before_closed_budget_and_rejects_slow_io(tmp_path,monkeypatch):
    import json
    from vehicle_task_rl.synthetic.budget import RunBudget
    for name,slow in (('normal',False),('slow',True)):
        folder=tmp_path/name; meter=RunBudget(folder/'budget.json',7200); meter.begin_session()
        if slow:
            readings=iter((0.,31.))
            monkeypatch.setattr(probe().time,'perf_counter',lambda:next(readings))
        before=meter.elapsed_seconds()
        row=probe().close_and_publish(terminal_example(),meter,folder,False)
        assert meter.state['session_start_utc'] is None
        assert meter.elapsed_seconds()>=before+30
        assert json.loads((folder/'summary.json').read_text())==row
        assert row['complete'] is (not slow)
        if slow: assert row['assessment']=='rejected_no_comparison'
