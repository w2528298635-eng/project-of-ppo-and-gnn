"""Single actor-baseline gain probe: original ordering and safe paired closure."""
import copy
import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import ppo_progress_batch_probe_20261009 as p
from experiments.ppo_progress_kernel_20261009 import ProgressPPO
from experiments.ppo_update_attribution import lifecycle as l
from tests.day.test_ppo_signal_kernel import fixture, collect, assert_state_equal, day


def module():
    assert importlib.util.find_spec('experiments.ppo_actor_baseline_gain_20261010'), 'Gain probe implementation absent'
    return importlib.import_module('experiments.ppo_actor_baseline_gain_20261010')


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('mode', ['mc_oldv', 'mc_zero'])
def test_real_update_matches_original_random_ppo_for_only_actor_signal(device, mode):
    # Changing order, targets, RNG, clipping or Adam fails exact parity.
    assert device != 'cuda' or torch.cuda.is_available()
    c = module(); base, schema, _ = fixture(n=4)
    b = collect(base, schema, n=4); b.finish(1., 1.)
    original = copy.deepcopy(b.advantages); returns = b.returns.copy()
    a, z = copy.deepcopy(base).to(device), copy.deepcopy(base).to(device)
    oa, oz = torch.optim.Adam(a.parameters(), lr=3e-5), torch.optim.Adam(z.parameters(), lr=3e-5)
    target = copy.copy(b)
    target.advantages = original.copy() if mode == 'mc_oldv' else returns.copy()
    options = dict(epochs=2, minibatch_size=8, target_kl=.02, full_buffer_diagnostics=True)
    torch.manual_seed(919); torch.cuda.manual_seed_all(919)
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    expected = ProgressPPO(a, oa, schema, order_mode='random', **options).update(target)
    after = (torch.get_rng_state(), torch.cuda.get_rng_state_all())
    torch.set_rng_state(cpu); torch.cuda.set_rng_state_all(gpu)
    actual = c.BaselinePPO(z, oz, schema, baseline=mode, **options).update(b)
    assert actual == expected and actual['progress_balanced_order'] == 0
    assert_state_equal(a.state_dict(), z.state_dict()); assert_state_equal(oa.state_dict(), oz.state_dict())
    assert_state_equal(after, (torch.get_rng_state(), torch.cuda.get_rng_state_all()))
    for x, y in zip(a.parameters(), z.parameters()): assert_state_equal(x.grad, y.grad)
    np.testing.assert_array_equal(b.advantages, original); np.testing.assert_array_equal(b.returns, returns)


def test_two_arms_start_same_bc_fresh_adam_and_both_random():
    c = module(); m, s, _ = fixture(n=4)
    arms = c.make_arms(m, s)
    assert set(arms) == {'mc_oldv', 'mc_zero'}
    for name, arm in arms.items():
        assert arm['ppo'].baseline == name and arm['ppo'].order_mode == 'random'
        assert arm['optimizer'].state == {} and arm['counts'] == [0]*12
        assert_state_equal(arm['model'].state_dict(), m.state_dict())
    assert arms['mc_oldv']['model'] is not arms['mc_zero']['model']


def test_frozen_plan_has_six_complete_pairs_and_eight_exposures_each():
    c = module(); days = [day(str(i), 4) for i in range(12)]
    with c.progress_runtime():
        plan = p.episode_plan(days, 10091002)
        assert len(plan) == 96 and [plan.count(i) for i in range(12)] == [8]*12
        assert len(list(p.group_plan(plan, 16))) == 6
        for j in range(0,96,4): assert len(set(plan[j:j+4])) == 1
        with pytest.raises(ValueError): p.episode_plan(days, 10091001)


def test_nested_runtime_restores_old_globals_on_error():
    c = module(); old = (p.RUN, p.SEEDS, p.NAMES, p.make_arms, l.RUN, l.worker, l.freeze_inputs)
    with pytest.raises(RuntimeError):
        with c.runtime(), c.progress_runtime():
            assert p.RUN == l.RUN == c.RUN and p.make_arms == c.make_arms
            raise RuntimeError('consumer failed')
    assert old == (p.RUN, p.SEEDS, p.NAMES, p.make_arms, l.RUN, l.worker, l.freeze_inputs)
    assert c.requires_runtime('full') is False and c.requires_runtime('targeted_final') is False


def test_pair_checkpoint_binds_baseline_order_and_exposure(tmp_path):
    c = module(); m, s, _ = fixture(n=4); arms = c.make_arms(m,s)
    with c.progress_runtime():
        c.publish_pair(tmp_path/'results', tmp_path/'checkpoints', arms, 0, 10091002, {'sha':'frozen'})
        states = c.load_pair(tmp_path/'results', tmp_path/'checkpoints', 10091002, {'sha':'frozen'})
    for name, state in states.items():
        assert state['actor_baseline'] == name and state['order_mode'] == 'random'
        assert state['counts'] == [0]*12 and state['resume_authorized'] is False
    with pytest.raises(ValueError):
        c.publish_pair(tmp_path/'results', tmp_path/'checkpoints', arms, 0, 10091002, {'sha':'frozen'})


def test_asymmetric_or_invalid_pair_cannot_advance_commit(tmp_path):
    c = module(); m,s,_=fixture(n=4); arms=c.make_arms(m,s)
    c.publish_pair(tmp_path/'results',tmp_path/'checkpoints',arms,0,10091002,{})
    before=(tmp_path/'results/pair_commit.json').read_bytes()
    arms['mc_zero']['counts'][0]=4
    with pytest.raises(ValueError): c.publish_pair(tmp_path/'results',tmp_path/'checkpoints',arms,1,10091002,{})
    assert (tmp_path/'results/pair_commit.json').read_bytes()==before
    assert not (tmp_path/'checkpoints/mc_oldv/pair-0001.pt').exists()


def test_short_gain_gate_not_coverage_or_best_validation_selection():
    c=module()
    def endpoint(values): return dict(days=[dict(instance_id=str(i),total_tardiness=x) for i,x in enumerate(values)],total_tardiness=sum(values))
    base=dict(train=endpoint([100,100]),validation=endpoint([100,100,100]))
    good=dict(train=endpoint([99,99]),validation=endpoint([97,97,97]))
    assert c.gain_comparisons(dict(initial=base,arms={'mc_oldv':base,'mc_zero':good}))['screening']['mc_zero']['passed'] is True
    good['train']=endpoint([101,101])
    assert c.gain_comparisons(dict(initial=base,arms={'mc_oldv':base,'mc_zero':good}))['screening']['mc_zero']['passed'] is False
    good['train']=endpoint([99,99]); good['validation']=endpoint([90,101,101])
    assert c.gain_comparisons(dict(initial=base,arms={'mc_oldv':base,'mc_zero':good}))['screening']['mc_zero']['passed'] is False


def test_input_freeze_binds_validation_bytes_without_test_days():
    c=module(); root=Path(__file__).resolve().parents[2]
    inputs=c.freeze_inputs(root)
    assert len(inputs['training_ids'])==12 and len(inputs['validation_ids'])==6
    assert set(inputs['training_ids']).isdisjoint(inputs['validation_ids'])
    assert len(inputs['input_hashes'])==25
    assert all('test-' not in x for x in inputs['training_ids']+inputs['validation_ids'])


def test_root_publication_reserve_accounts_wall_even_with_forged_ledger(tmp_path,monkeypatch):
    c=module(); d=tmp_path/'diagnostics'/c.RUN; d.mkdir(parents=True)
    l.publish_json(d/'budget.json',dict(limit_seconds=14400,epoch=c.EPOCH,deadline=c.DEADLINE,
        elapsed_seconds=1.,session_start_utc=None,sessions=1,reserve_seconds=1800))
    monkeypatch.setattr(c.time,'time',lambda:c.EPOCH+14401)
    with pytest.raises(TimeoutError): c.publication_budget(d,extra_reserve=1800)
    assert l.read(d/'budget.json')['elapsed_seconds']>=14401


@pytest.mark.parametrize('field,value',[('epoch',1791594781),('deadline',1791609181),('session_start_utc',None),('sessions',2)])
def test_fresh_budget_rejects_reset_or_extended_clock(tmp_path,field,value):
    c=module(); row=dict(limit_seconds=14400,epoch=1791594780,deadline=1791609180,elapsed_seconds=0.,
        session_start_utc=1791594780,sessions=1,owner_pid=None,reserve_seconds=1800)
    row[field]=value; l.publish_json(tmp_path/'budget.json',row)
    with pytest.raises(ValueError): c.require_fresh_budget(tmp_path/'budget.json')


@pytest.mark.parametrize('change', ['partial','repeat_task','horizon','tardiness'])
def test_eval_terminal_replay_catches_incomplete_or_wrong_certificate(change):
    c=module(); m,s,_=fixture(n=4); d=day('cert',4)
    record=p.evaluate_model(m,[d],s)['days'][0]
    if change=='partial': record['complete']=False
    elif change=='repeat_task': record['actions'][-1]=record['actions'][0]
    elif change=='horizon': record['makespan']=721.
    else: record['total_tardiness']+=1.
    with pytest.raises(ValueError): c.verify_evaluation(dict(days=[record],total_tardiness=record['total_tardiness']),[d])


def test_real_six_atomic_updates_final_only_and_root_verifier(tmp_path_factory,monkeypatch):
    c=module(); base,s,g=fixture(n=4)
    from vehicle_task_rl.models.actor_critic import HeteroActorCritic
    m=HeteroActorCritic(g.vehicle_x.shape[1],g.task_x.shape[1],8,2,3)
    assert len(m.state_dict())==66
    for parameter in m.parameters(): parameter.requires_grad_(False)
    train=[day(f't{i}',4) for i in range(12)]; valid=[day(f'v{i}',4) for i in range(6)]
    # Keep native immutable-generation paths below Windows MAX_PATH in owned gates.
    # Only the fixture root changes; real updates, checkpoint I/O and replay stay real.
    root=tmp_path_factory.mktemp('g'); d=root/'diagnostics'/c.RUN; out=root/'results'/c.RUN; ck=root/'checkpoints'/c.RUN/str(c.SEED)
    d.mkdir(parents=True); out.mkdir(parents=True)
    parent=root/'parent.pt'; torch.save(dict(model_state=m.state_dict()),parent)
    monkeypatch.setattr(c,'PARENT_SHA',l.sha(parent))
    protocol=l.read(Path(__file__).resolve().parents[2]/'diagnostics'/c.RUN/'protocol_frozen.json')
    with c.progress_runtime(): plan=list(p.episode_plan(train,c.SEED))
    inputs=dict(training_ids=[x.instance_id for x in train],validation_ids=[x.instance_id for x in valid],
        episode_plan=plan,input_hashes={str(parent):c.PARENT_SHA})
    source=l.hashes([parent])
    l.publish_json(d/'input_gate.json',inputs); l.publish_json(d/'protocol_frozen.json',protocol); l.publish_json(d/'source_gate.json',source)
    actual_protocol={**protocol,'training_ids':inputs['training_ids'],'validation_ids':inputs['validation_ids'],
        'episode_plan':plan,'parent_sha256':c.PARENT_SHA,'reward_scale':p.REWARD_SCALE,'shared_on_policy_trajectories':False}
    l.publish_json(out/'protocol.json',actual_protocol)
    identity=dict(parent_hash=c.PARENT_SHA,protocol_hash=l.sha(out/'protocol.json'),source_hashes=source,episode_plan=plan)
    rows=[]; report=dict(seed=c.SEED,blocks_completed=0)
    with c.progress_runtime():
        p.run_seed(m,train,valid,s,report,out/str(c.SEED),ck,identity,log=lambda event,**x:rows.append(dict(event=event,**x)),should_stop=lambda:False)
    report.update(identity=identity,initial={split:p.evaluate_model(m,days,s) for split,days in [('train',train),('validation',valid)]},
        ect={split:p.evaluate_ect(days) for split,days in [('train',train),('validation',valid)]})
    report['final_checkpoint_pointers']=l.read(out/str(c.SEED)/'pair_commit.json')['pointers']
    report['final_checkpoint_generations']={n:torch.load(ck/n/'pair-0006.pt',weights_only=False)['sha256'] for n in c.NAMES}
    report['endpoint_sha256']=l.sha(out/str(c.SEED)/'endpoint.json')
    l.publish_json(out/'gain_report.json',report)
    import json
    with (out/'metrics.jsonl').open('w',encoding='utf-8') as f:
        f.write('\n'.join(json.dumps(l.json_native(x),allow_nan=False) for x in rows))
    l.publish_json(out/'summary.json',dict(report_sha256=l.sha(out/'gain_report.json')))
    # Replace only fixture input I/O; update, checkpoint and schedule replay stay real.
    monkeypatch.setattr(l.ExperimentConfig,'load',lambda path:SimpleNamespace(processed_dir=root))
    monkeypatch.setattr(l,'load_day_instances',lambda folder,split:train if split=='train' else valid)
    assert c.verify_gain(root)==l.read(out/'gain_report.json')
    assert [x['block'] for x in rows]==[1,2,3,4,5,6]
    for n in c.NAMES: assert report['arms'][n]['counts']==[8]*12
    # Exercise the native transaction; fake only expensive external baseline I/O.
    monkeypatch.setattr(c,'source_paths',lambda root:[parent])
    baseline=dict(source=source,protected={'fixture':'unchanged'},prior={'fixture':'unchanged'})
    for name in ('pre_full_baseline','post_full_baseline','post_worker_baseline'): l.publish_json(d/(name+'.json'),baseline)
    def capture(root):
        assert l.RUN==c.RUN
        return baseline,0.1
    monkeypatch.setattr(l,'capture_baseline',capture)
    monkeypatch.setattr(c.time,'time',lambda:c.EPOCH+100)
    budget=dict(limit_seconds=14400,epoch=c.EPOCH,deadline=c.DEADLINE,elapsed_seconds=100.,
        session_start_utc=None,sessions=1,reserve_seconds=1800)
    l.publish_json(d/'budget.json',budget)
    l.publish_json(d/'coordinator_session.json',dict(session_id=123,actual_pid=11))
    l.publish_json(d/'coordinator_terminal.json',dict(pid=11,returncode=0))
    for prefix,pid,launcher,token in [('full',16,15,'b'*32),('worker',13,12,'a'*32)]:
        info=dict(owner_pid=pid,owner_exited=True,descendants_exited=True,timed_out=False,descendant_cleanup_required=False,
            actual_returncode=0,launcher_returncode=0,returncode=0)
        l.publish_json(d/('full_gate.json' if prefix=='full' else 'owner_exit.json'),info)
        l.publish_json(d/(prefix+'_identity.json'),dict(pid=pid,launcher_pid=launcher,supervisor_pid=11,token=token))
        l.publish_json(d/(prefix+'_ack.json'),dict(pid=pid,token=token))
    pending=dict(status='pending_coordinator_exit',safety_verified=True,formal_data_modified=False,report_sha256=l.sha(out/'gain_report.json'),complete=False)
    l.publish_json(out/'summary.json',pending)
    assert c.finalize(root,observed_session=123,observed_pid=11,observed_returncode=0,extra_reserve=1800)['complete'] is True
    final=l.read(out/'summary.json')
    assert all(final[k] is True for k in ('complete','training_complete','safety_verified','owner_exit_verified','coordinator_exit_verified'))
    assert set(final['aggregate']['screening'])=={'mc_oldv','mc_zero'}
    assert l.read(d/'budget.json')['elapsed_seconds']==1900 and l.read(d/'budget.json')['session_start_utc'] is None
    # A changed endpoint may not be re-sealed as if it were the original evaluated model.
    endpoint=l.read(out/str(c.SEED)/'endpoint.json'); endpoint['arms']['mc_zero']['validation']['total_tardiness']+=1
    l.publish_json(out/str(c.SEED)/'endpoint.json',endpoint)
    with pytest.raises(ValueError): c.verify_gain(root)
    l.publish_json(d/'budget.json',budget); l.publish_json(out/'summary.json',pending)
    with pytest.raises(ValueError): c.finalize(root,observed_session=123,observed_pid=11,observed_returncode=0,extra_reserve=1800)
    rejected=l.read(out/'summary.json'); ledger=l.read(d/'budget.json')
    assert rejected['complete'] is False and 'aggregate' not in rejected and rejected['assessment']=='failed_no_comparison'
    assert ledger['complete'] is False and ledger['elapsed_seconds']>=1900 and ledger['session_start_utc'] is None


def test_real_partial_block_rolls_back_both_arms_without_commit():
    c=module(); m,s,_=fixture(n=4); arms=c.make_arms(m,s); bank=[day(str(i),4) for i in range(12)]
    before={n:copy.deepcopy(a['model'].state_dict()) for n,a in arms.items()}
    with c.progress_runtime():
        result=p.train_block(arms,bank,s,tuple(i for i in range(4) for _ in range(4)),seed=c.SEED,ordinal=0,
            should_stop=lambda:sum(arms['mc_oldv']['counts'])>=16)
    assert result is None
    for n,a in arms.items():
        assert a['counts']==[0]*12 and a['optimizer'].state=={}
        assert_state_equal(before[n],a['model'].state_dict())


@pytest.mark.parametrize('mode',['full','targeted_final'])
def test_test_entry_never_installs_gain_runtime(mode,monkeypatch):
    c=module(); before=(l.RUN,l.freeze_inputs,l.worker); seen=[]
    monkeypatch.setattr(l,'handshake',lambda *args:None)
    monkeypatch.setitem(__import__('sys').modules,'pytest',SimpleNamespace(main=lambda args:seen.append((l.RUN,l.freeze_inputs,l.worker)) or 0))
    assert c.main(['--mode',mode])==0 and seen==[before]


@pytest.mark.parametrize('proof',[
    dict(launcher_exited=True,descendants_exited=True,active_processes=0,failed=True),
    dict(launcher_exited=False,descendants_exited=True,active_processes=0,failed=True),
    dict(launcher_exited=True,descendants_exited=False,active_processes=1,failed=True),
])
def test_owned_startup_cleanup_only_accepts_full_exit_proof(tmp_path,proof):
    c=module(); l.publish_json(tmp_path/'full_cleanup.json',proof)
    assert c.owned_failure_cleanup(tmp_path,'full') is (proof['launcher_exited'] and proof['descendants_exited'] and proof['active_processes']==0)


@pytest.mark.parametrize('change',['none','nonce','owner','supervisor','launcher'])
def test_root_owned_exit_binding_rejects_replayed_or_foreign_ack(tmp_path,change):
    c=module(); identity=dict(pid=13,launcher_pid=12,supervisor_pid=11,token='a'*32)
    ack=dict(pid=13,token='a'*32)
    info=dict(owner_pid=13,owner_exited=True,descendants_exited=True,timed_out=False,
        descendant_cleanup_required=False,actual_returncode=0,launcher_returncode=0,returncode=0)
    if change=='nonce': ack['token']='b'*32
    elif change=='owner': info['owner_pid']=14
    elif change=='supervisor': identity['supervisor_pid']=14
    elif change=='launcher': identity['launcher_pid']=13
    l.publish_json(tmp_path/'worker_identity.json',identity); l.publish_json(tmp_path/'worker_ack.json',ack)
    if change=='none': c.verify_exit_binding(tmp_path,'worker',info,coordinator_pid=11)
    else:
        with pytest.raises(ValueError): c.verify_exit_binding(tmp_path,'worker',info,coordinator_pid=11)


def test_root_finalize_owns_runtime_and_restores_even_when_consumer_fails(monkeypatch,tmp_path):
    c=module(); before=(l.RUN,l.source_paths,l.freeze_inputs); observed=[]
    def consumer(*args,**kwargs):
        observed.append((l.RUN,l.source_paths,l.freeze_inputs))
        raise RuntimeError('tail failed')
    monkeypatch.setattr(c,'_finalize',consumer,raising=False)
    with pytest.raises(RuntimeError,match='tail failed'):
        c.finalize(tmp_path,observed_session=1,observed_pid=2,observed_returncode=0,extra_reserve=1800)
    assert observed==[(c.RUN,c.source_paths,c.freeze_inputs)]
    assert before==(l.RUN,l.source_paths,l.freeze_inputs)


def test_root_tail_reserve_must_cover_latest_snapshot(tmp_path):
    c=module(); l.publish_json(tmp_path/'budget.json',dict(limit_seconds=14400,epoch=c.EPOCH,deadline=c.DEADLINE,
        elapsed_seconds=1.,session_start_utc=None,sessions=1,reserve_seconds=2400))
    with pytest.raises(ValueError): c.publication_budget(tmp_path,extra_reserve=1800)
