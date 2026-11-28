"""Order-only curriculum comparison and safe KL-stop contracts."""
import copy
import importlib
import json
from pathlib import Path
import shutil
from collections import Counter

import pytest
import torch

from tests.day.test_two_case_probe import fixture_inputs, assert_nested_equal


def probe():
    return importlib.import_module('experiments.curriculum_probe_20261007')


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_plan_changes_only_batch_order_not_case_exposure():
    # Duplicating easy cases or dropping hard cases would create a false advantage.
    plans = probe().build_plans()
    assert len(plans['curriculum']) == len(plans['mixed']) == 240
    assert Counter(plans['curriculum']) == Counter(plans['mixed'])
    assert plans['curriculum'] != plans['mixed']
    assert all(sum((4,4,6,6,8,8)[i] for i in batch) == 72
               for plan in plans.values() for batch in plan)
    for plan in plans.values():
        assert Counter(i for batch in plan for i in batch) == {
            0:990, 1:990, 2:420, 3:420, 4:270, 5:270}
    assert all(set(b) <= {0,1} for b in plans['curriculum'][:80])
    assert set(i for b in plans['curriculum'][80:160] for i in b) == {0,1,2,3}
    assert set(i for b in plans['curriculum'][160:] for i in b) == set(range(6))
    assert plans == probe().build_plans()


def test_validator_accepts_real_kl_stop_but_not_unexplained_partial_coverage():
    # The previous probe falsely rejected a valid KL stop after one minibatch.
    _, _, model = fixture_inputs()
    stats = dict(optimized_transitions=32, unique_optimized_transitions=32,
                 optimization_coverage=32/72, full_buffer_diagnostics_complete=1,
                 kl_early_stop=1., kl_trigger_batch=2, ppo_minibatches=1.,
                 epochs_completed=0,
                 policy_loss=.03, value_loss=.00004, approx_kl=.022)
    probe().validate_optimization(stats, model, 72)
    for changes in ({'kl_early_stop':0.}, {'optimized_transitions':0},
                    {'full_buffer_diagnostics_complete':0}, {'policy_loss':float('nan')},
                    {'unique_optimized_transitions':73}, {'optimization_coverage':.9}):
        with pytest.raises(ValueError):
            probe().validate_optimization({**stats, **changes}, model, 72)
    with pytest.raises(ValueError):
        probe().validate_optimization({**stats,'kl_early_stop':0.,'kl_trigger_batch':0,
            'optimized_transitions':72,'unique_optimized_transitions':72,
            'optimization_coverage':1.,'ppo_minibatches':3.,'epochs_completed':1},model,72)


@pytest.mark.parametrize('size,indices', [(4,(0,1)*9), (6,(2,3)*6), (8,(4,5)*4+(4,))])
def test_collection_is_full_days_72_states_and_seeds_follow_case_ordinal(size, indices):
    schema, bank, model = fixture_inputs()
    counts = [0]*6
    buffer, rows = probe().collect_batch(model, bank, schema, indices, counts)
    assert len(buffer) == 72 and sum(e.done for e in buffer.entries) == 72//size
    assert all(r['complete'] and r['makespan'] <= 720 for r in rows)
    assert counts == [indices.count(i) for i in range(6)]
    assert {e.instance.instance_id for e in buffer.entries} == {bank[i].instance_id for i in indices}
    with pytest.raises(ValueError):
        probe().collect_batch(model, bank, schema, indices[:-1], [0]*6)


def test_pair_real_ppo_does_not_modify_parent_or_global_rng():
    schema, bank, parent = fixture_inputs()
    before = copy.deepcopy(parent.state_dict())
    arms = probe().make_arms(parent, schema)
    rng = torch.get_rng_state().clone()
    plans = {'curriculum':[(0,1)*9], 'mixed':[(2,3)*6]}
    row = probe().run_pair(arms, bank, schema, plans, 0)
    assert torch.equal(rng, torch.get_rng_state())
    assert_nested_equal(before, parent.state_dict())
    assert row['curriculum']['case_complete_days'] == [9,9,0,0,0,0]
    assert row['mixed']['case_complete_days'] == [0,0,6,6,0,0]
    assert all(r['optimized_transitions'] > 0 for r in row.values())
    assert arms['curriculum']['case_complete_days'] == [9,9,0,0,0,0]


@pytest.mark.parametrize('error', [TimeoutError, ValueError])
def test_late_failure_rolls_back_models_nonempty_adam_and_episode_counters(error, monkeypatch):
    schema, bank, parent = fixture_inputs()
    p = probe(); arms = p.make_arms(parent,schema)
    plans = {'curriculum':[(0,1)*9]*2, 'mixed':[(2,3)*6]*2}
    p.run_pair(arms,bank,schema,plans,0)
    saved = {n:(copy.deepcopy(a['model'].state_dict()),copy.deepcopy(a['optimizer'].state_dict()),
                list(a['case_complete_days'])) for n,a in arms.items()}
    actual = arms['mixed']['ppo'].update
    def fail(buffer):
        actual(buffer)
        raise error('late optimization failure')
    monkeypatch.setattr(arms['mixed']['ppo'],'update',fail)
    if error is TimeoutError:
        assert p.run_pair(arms,bank,schema,plans,1) is None
    else:
        with pytest.raises(ValueError,match='late optimization'):
            p.run_pair(arms,bank,schema,plans,1)
    for n,a in arms.items():
        assert_nested_equal(a['model'].state_dict(),saved[n][0])
        assert_nested_equal(a['optimizer'].state_dict(),saved[n][1])
        assert a['case_complete_days'] == saved[n][2]


def test_partial_result_cannot_support_order_effect():
    # Mid-run case exposure differs, even if curriculum currently has lower cost.
    p = probe()
    assert p.assess(complete=False,safety=True,totals={'curriculum':100.,'mixed':200.}) == 'partial_no_order_conclusion'
    assert p.assess(complete=True,safety=False,totals={'curriculum':100.,'mixed':200.}) == 'safety_failed'
    assert p.assess(complete=True,safety=True,totals={'curriculum':100.,'mixed':200.}) == 'curriculum_lower_tardiness_single_seed'
    assert p.assess(complete=True,safety=True,totals={'curriculum':200.,'mixed':100.}) == 'mixed_lower_tardiness_single_seed'
    assert p.assess(complete=True,safety=True,totals={'curriculum':100.,'mixed':100.}) == 'tie_single_seed'


def test_previous_run_must_be_terminal_closed_and_unlocked(tmp_path):
    p=probe(); old=tmp_path/'results/two_case_probe_20261007'; old.mkdir(parents=True)
    (old/'summary.json').write_text(json.dumps({'status':'failed','safety_verified':True}))
    (old/'budget.json').write_text(json.dumps({'session_start_utc':None,'elapsed_seconds':10.,'limit_seconds':7200.}))
    p.require_previous_terminal(tmp_path)
    (old/'run.lock').write_text('active')
    with pytest.raises(ValueError):
        p.require_previous_terminal(tmp_path)
    (old/'run.lock').unlink()
    (old/'budget.json').write_text(json.dumps({'session_start_utc':1.,'elapsed_seconds':10.,'limit_seconds':7200.}))
    with pytest.raises(ValueError):
        p.require_previous_terminal(tmp_path)


def entry_root(tmp_path,monkeypatch):
    p=probe(); real=Path(__file__).resolve().parents[2]
    cfg=p.ExperimentConfig.load(real/'configs/train_day_v2.yaml')
    source=tmp_path/'experiments/probe.py'; source.parent.mkdir()
    shutil.copy2(p.__file__,source)
    test=tmp_path/'tests/day/test_curriculum_probe.py'; test.parent.mkdir(parents=True)
    shutil.copy2(__file__,test)
    for name in ('tiny_days.json','references.json'):
        target=tmp_path/'results/tiny_overfit_probe_20261006'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(real/'results/tiny_overfit_probe_20261006'/name,target)
    old=real/'checkpoints/tiny_overfit_probe_20261006'; target=tmp_path/'checkpoints/tiny_overfit_probe_20261006'
    target.mkdir(parents=True)
    pointer=torch.load(old/'initial.pt',map_location='cpu',weights_only=False)
    for name in ('initial.pt',pointer['generation']):
        shutil.copy2(old/name,target/name)
    previous=tmp_path/'results/two_case_probe_20261007'; previous.mkdir(parents=True)
    (previous/'summary.json').write_text(json.dumps({'status':'failed','safety_verified':True}))
    (previous/'budget.json').write_text(json.dumps({'session_start_utc':None,'elapsed_seconds':10.,'limit_seconds':7200.}))
    monkeypatch.setattr(p,'__file__',str(source))
    monkeypatch.setattr(p,'STAGE_BATCHES',8)
    monkeypatch.setattr(p.ExperimentConfig,'load',lambda path:cfg)
    # Only the expensive external protection audit is replaced; all I/O/PPO is real.
    monkeypatch.setattr(p,'capture_identity',lambda cfg:{'old_artifacts':{},'data_hash':'fixed'})
    return p,cfg


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_real_entry_three_stages_final_reload_and_no_repeat(tmp_path,monkeypatch,device):
    if device=='cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    p,cfg=entry_root(tmp_path,monkeypatch)
    real_evaluate=p.evaluate
    monkeypatch.setattr(p,'evaluate',lambda *a,**kw:real_evaluate(*a,**{**kw,'samples':min(kw.get('samples',0),2)}))
    assert p.main(['--device',device])==0
    out=tmp_path/'results'/p.RUN
    summary=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    assert summary['complete'] and summary['safety_verified'] and summary['pairs_completed']==24
    assert summary['arms']['curriculum']['case_complete_days']==[99,99,42,42,27,27]
    assert summary['arms']['mixed']['case_complete_days']==[99,99,42,42,27,27]
    assert summary['comparison_basis']=='equal final complete-day exposure; batch order only'
    assert not summary['convergence_claim'] and not summary['generalization_claim']
    assert all(len(summary['arms'][n]['four_task_policy_traces'])==2 for n in p.NAMES)
    assert not (out/'run.lock').exists()
    budget=json.loads((out/'budget.json').read_text())
    assert budget['session_start_utc'] is None and budget['sessions']==1
    schema,_,_=p.load_feature_schema(cfg.processed_dir/'normalization.json')
    bank=p.load_bank(tmp_path/'results/tiny_overfit_probe_20261006/tiny_days.json',p.BANK_HASH)
    g=p.build_state_graph(bank[0],p.new_env().reset(bank[0]),schema,5,action_time_features=True)
    for name in p.NAMES:
        state=p.load_committed_pair(out,tmp_path/'checkpoints'/p.RUN)[name]
        assert state['pairs_completed']==24 and state['evaluation_only']
        model=p.HeteroActorCritic(g.vehicle_x.shape[1],g.task_x.shape[1],128,2,3).to(device)
        model.load_state_dict(state['model_state'],strict=True)
        assert real_evaluate(model,bank,schema)['total_tardiness']==summary['arms'][name]['final']['total_tardiness']
    before=(out/'budget.json').read_bytes()
    with pytest.raises(ValueError,match='Existing probe'):
        p.main(['--device',device])
    assert (out/'budget.json').read_bytes()==before


def test_entry_failure_keeps_original_error_and_closes_budget(tmp_path,monkeypatch):
    p,_=entry_root(tmp_path,monkeypatch)
    def fail(*args):
        raise RuntimeError('bank identity rejected')
    monkeypatch.setattr(p,'load_bank',fail)
    with pytest.raises(RuntimeError,match='bank identity rejected'):
        p.main(['--device','cpu'])
    out=tmp_path/'results'/p.RUN
    summary=json.loads((out/'summary.json').read_text())
    assert summary['status']=='failed' and not summary['complete'] and summary['safety_verified']
    assert 'bank identity rejected' in summary['error']
    assert not (out/'run.lock').exists()
    assert json.loads((out/'budget.json').read_text())['session_start_utc'] is None


def test_second_arm_publication_failure_keeps_previous_pair_loadable(tmp_path,monkeypatch):
    p=probe(); out=tmp_path/'results'; ckpt=tmp_path/'checkpoints'
    def states(pair):
        return {n:{'run':p.RUN,'arm':n,'pairs_completed':pair,'model_state':{'w':torch.tensor([float(pair)])}}
                for n in p.NAMES}
    p.publish_pair(out,ckpt,states(1),1,'pair')
    manifest=(out/'pair_commit.json').read_bytes()
    actual=p.save_probe_checkpoint
    def fail_second(path,state):
        if state['arm']=='mixed':
            raise OSError('second arm publication')
        return actual(path,state)
    monkeypatch.setattr(p,'save_probe_checkpoint',fail_second)
    with pytest.raises(OSError,match='second arm'):
        p.publish_pair(out,ckpt,states(2),2,'pair')
    assert (out/'pair_commit.json').read_bytes()==manifest
    assert all(s['pairs_completed']==1 for s in p.load_committed_pair(out,ckpt).values())


def short_entry(tmp_path,monkeypatch):
    p,cfg=entry_root(tmp_path,monkeypatch)
    monkeypatch.setattr(p,'build_plans',lambda:{n:[(0,1)*9] for n in p.NAMES})
    actual=p.evaluate
    monkeypatch.setattr(p,'evaluate',lambda *a,**kw:actual(*a,**{**kw,'samples':0}))
    return p,cfg


def test_second_final_evaluation_failure_keeps_paired_training_checkpoint(tmp_path,monkeypatch):
    p,_=short_entry(tmp_path,monkeypatch)
    actual=p.evaluate; calls=0
    def fail_fifth(*a,**kw):
        nonlocal calls
        calls+=1
        if calls==5:
            raise RuntimeError('second final evaluation')
        return actual(*a,**kw)
    monkeypatch.setattr(p,'evaluate',fail_fifth)
    with pytest.raises(RuntimeError,match='second final'):
        p.main(['--device','cpu'])
    out=tmp_path/'results'/p.RUN; ckpt=tmp_path/'checkpoints'/p.RUN
    manifest=json.loads((out/'pair_commit.json').read_text())
    assert manifest['phase']=='pair' and manifest['pairs_completed']==1
    assert all(not s['evaluation_only'] for s in p.load_committed_pair(out,ckpt).values())
    assert not json.loads((out/'summary.json').read_text())['complete']


@pytest.mark.parametrize('fault',['budget_close','final_summary','persistent_summary'])
def test_transient_terminal_io_failure_cannot_leave_success_after_guard_retry(tmp_path,monkeypatch,fault):
    p,_=short_entry(tmp_path,monkeypatch); failed=False
    if fault=='budget_close':
        actual=p.RunBudget.close_session
        def bad_close(self):
            nonlocal failed
            if not failed:
                failed=True
                raise OSError('terminal budget fault')
            return actual(self)
        monkeypatch.setattr(p.RunBudget,'close_session',bad_close)
    else:
        actual=p.atomic_json
        def bad_publish(path,data):
            nonlocal failed
            if path.name=='summary.json' and 'elapsed_seconds' in data and (not failed or fault=='persistent_summary'):
                failed=True
                raise OSError('terminal summary fault')
            return actual(path,data)
        monkeypatch.setattr(p,'atomic_json',bad_publish)
    with pytest.raises(OSError,match='terminal'):
        p.main(['--device','cpu'])
    out=tmp_path/'results'/p.RUN
    summary=json.loads((out/'summary.json').read_text())
    if fault=='persistent_summary':
        assert not summary['complete'] and summary['assessment'] not in (
            'curriculum_lower_tardiness_single_seed','mixed_lower_tardiness_single_seed','tie_single_seed')
        return
    assert not summary['complete'] and summary['status']=='closure_failed'
    assert summary['assessment']=='closure_failed' and 'terminal' in summary['closure_error']
    assert not (out/'run.lock').exists()
    assert json.loads((out/'budget.json').read_text())['session_start_utc'] is None
