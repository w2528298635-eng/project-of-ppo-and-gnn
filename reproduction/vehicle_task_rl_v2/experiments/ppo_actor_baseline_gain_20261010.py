"""Six fresh paired updates: actor MC-oldV versus MC-zero, original random order.

Old science/lifecycle sources are read-only; explicit scoped bindings are restored.
Single-seed engineering gain validation, not convergence or generalization proof.
"""
import argparse
import copy
from contextlib import contextmanager
import math
import os
from pathlib import Path
import sys
import time
import uuid

import numpy as np
import torch

from experiments import ppo_campaign_20261010 as owned
from experiments import ppo_progress_batch_probe_20261009 as p
from experiments.ppo_actor_baseline_pair_20261010 import signal_buffer
from experiments.ppo_progress_kernel_20261009 import ProgressPPO
from experiments.ppo_update_attribution import lifecycle as l
from experiments.ppo_update_attribution.contract import PARENT_SHA
from experiments.critic_probe.runner import save_probe_checkpoint, load_probe_checkpoint
from vehicle_task_rl.synthetic.budget import RunBudget

RUN = 'ppo_actor_baseline_gain_20261010'
EPOCH = 1791594780
LIMIT = 14400
DEADLINE = 1791609180
SEED = 10091002
NAMES = ('mc_oldv', 'mc_zero')
ORIGINAL_FREEZE = l.freeze_inputs


class BaselinePPO(ProgressPPO):
    def __init__(self, *args, baseline, **kwargs):
        if baseline not in NAMES: raise ValueError('Frozen actor baseline required')
        self.baseline = baseline
        super().__init__(*args, order_mode='random', **kwargs)

    def update(self, buffer):
        return super().update(signal_buffer(buffer, self.baseline))


def make_arms(parent, schema, should_stop=lambda:False):
    arms = {}
    for name in NAMES:
        model = copy.deepcopy(parent)
        for parameter in model.parameters(): parameter.requires_grad_(True); parameter.grad = None
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
        policy = BaselinePPO(model, optimizer, schema, baseline=name, top_k=5, clip_ratio=.2,
            entropy_coefficient=.01, value_coefficient=.5, max_grad_norm=.5, epochs=4,
            minibatch_size=32, action_time_features=True, target_kl=.02,
            full_buffer_diagnostics=True, should_stop=should_stop)
        arms[name] = dict(model=model, optimizer=optimizer, ppo=policy, counts=[0]*12)
    return arms


def expected_counts(block, identity):
    if type(block) is not int or not 0 <= block <= 6: raise ValueError('Frozen complete pair boundary required')
    if block == 0: return [0]*12
    plan = identity.get('episode_plan', [])
    if len(plan) != 96 or any(type(i) is not int or not 0<=i<12 for i in plan):
        raise ValueError('Frozen full exposure plan required')
    return [plan[:block*16].count(i) for i in range(12)]


def publish_pair(results, checkpoints, arms, block, seed, identity):
    if seed != SEED or type(seed) is not int or set(arms) != set(NAMES): raise ValueError('Foreign paired update')
    counts = expected_counts(block, identity); paths = {n:Path(checkpoints)/n/f'pair-{block:04d}.pt' for n in NAMES}
    # All preconditions are checked before either immutable side is written.
    for n, arm in arms.items():
        if paths[n].exists() or arm['counts'] != counts: raise ValueError('Immutable pair or exposure mismatch')
        if any(not torch.isfinite(v).all() for v in arm['model'].state_dict().values()): raise ValueError('Nonfinite pair')
    pointers = {}
    for n, arm in arms.items():
        state = dict(run=RUN, seed=SEED, arm=n, actor_baseline=n, order_mode='random', blocks_completed=block,
            counts=counts, model_state=arm['model'].state_dict(), optimizer_state=arm['optimizer'].state_dict(),
            identity=identity, gamma=1., gae_lambda=1., resume_authorized=False)
        save_probe_checkpoint(paths[n], state)
        pointers[n] = dict(file=paths[n].name, sha256=l.sha(paths[n]))
    l.publish_json(Path(results)/'pair_commit.json', dict(seed=SEED, blocks_completed=block, pointers=pointers))


def load_pair(results, checkpoints, seed, identity):
    cursor = l.read(Path(results)/'pair_commit.json'); block = cursor['blocks_completed']
    if seed != SEED or cursor.get('seed') != SEED or set(cursor.get('pointers',{})) != set(NAMES):
        raise ValueError('Foreign pair cursor')
    counts = expected_counts(block, identity); states = {}
    for n in NAMES:
        row = cursor['pointers'][n]; path = Path(checkpoints)/n/row['file']
        if row['file'] != f'pair-{block:04d}.pt' or l.sha(path) != row['sha256']: raise ValueError('Pointer mismatch')
        state = load_probe_checkpoint(path)
        expected = dict(run=RUN, seed=SEED, arm=n, actor_baseline=n, order_mode='random', blocks_completed=block,
                        counts=counts, identity=identity, gamma=1., gae_lambda=1., resume_authorized=False)
        if any(state.get(k) != v for k,v in expected.items()) or l.sha(path) != row['sha256']:
            raise ValueError('Checkpoint baseline/order/exposure identity changed')
        if any(not torch.isfinite(v).all() for v in state['model_state'].values()): raise ValueError('Nonfinite checkpoint')
        states[n] = state
    return states


@contextmanager
def progress_runtime():
    values = dict(RUN=RUN, SEEDS=(SEED,), NAMES=NAMES, BATCHES={n:16 for n in NAMES},
        LAMBDAS={n:1. for n in NAMES}, make_arms=make_arms, publish_pair=publish_pair, load_pair=load_pair)
    before = {k:getattr(p,k) for k in values}
    try:
        for k,v in values.items(): setattr(p,k,v)
        yield
    finally:
        for k,v in before.items(): setattr(p,k,v)


def freeze_inputs(root):
    row = ORIGINAL_FREEZE(root)
    cfg = l.ExperimentConfig.load(Path(root)/'configs/train_day_v2.yaml')
    training, validation = p.select_pools(l.load_day_instances(cfg.processed_dir,'train'), l.load_day_instances(cfg.processed_dir,'validation'))
    if row['training_ids'] != [d.instance_id for d in training]: raise ValueError('Original TRAIN panel changed')
    row.pop('panels')
    ids = [d.instance_id for d in validation]; manifest = l.read(cfg.processed_dir/'manifest.json')
    files = [cfg.processed_dir/x['instance_path'] for x in manifest['records'] if x['instance_id'] in ids]
    if len(files) != 6: raise ValueError('Six frozen validation inputs required')
    row['input_hashes'].update(l.hashes(files)); row['validation_ids'] = ids
    with progress_runtime(): row['episode_plan'] = list(p.episode_plan(training, SEED))
    row.update(seed=SEED, test_days_read=False, final_only=True)
    return row


def source_paths(root):
    root = Path(root)
    return sorted(set([*owned.source_paths(root), root/'experiments/ppo_actor_baseline_pair_20261010.py',
        root/'experiments/ppo_progress_batch_probe_20261009.py', root/'experiments/ppo_progress_kernel_20261009.py',
        root/'tests/day/test_ppo_actor_baseline_pair_20261010.py', root/'tests/day/test_ppo_progress_batch_probe.py',
        root/'tests/day/test_ppo_progress_kernel.py', root/'experiments/ppo_actor_baseline_gain_20261010.py',
        root/'tests/day/test_ppo_actor_baseline_gain_20261010.py', root/'diagnostics'/RUN/'coordinator.py',
        root/'diagnostics'/RUN/'protocol_frozen.json']))


@contextmanager
def runtime():
    values = dict(RUN=RUN, EPOCH=EPOCH, LIMIT=LIMIT, DEADLINE=DEADLINE, source_paths=source_paths,
        freeze_inputs=freeze_inputs, launch_owned=launch_owned, worker=worker)
    before = {k:getattr(l,k) for k in values}
    try:
        for k,v in values.items(): setattr(l,k,v)
        yield
    finally:
        for k,v in before.items(): setattr(l,k,v)


def require_fresh_budget(path):
    b = RunBudget(path, LIMIT); s = b.state
    if (s.get('epoch') != EPOCH or s.get('deadline') != DEADLINE or s.get('session_start_utc') != EPOCH or
        s.get('sessions') != 1 or s.get('owner_pid') is not None or s.get('elapsed_seconds') != 0.):
        raise ValueError('Original fresh continuous ledger required; never reset/extend')
    return b


def gain_comparisons(report):
    return dict(comparisons={split:{n:p.paired_comparison(report['arms'][n][split],report['initial'][split])
        for n in NAMES} for split in ('train','validation')},
        candidate_vs_reference={split:p.paired_comparison(report['arms']['mc_zero'][split],report['arms']['mc_oldv'][split])
            for split in ('train','validation')}, screening={n:p.screening_gate(report['arms'][n],report['initial']) for n in NAMES},
        single_seed_only=True, stable_gain_claim=False, failure_cause_not_proven=True,
        test_evaluation=False, replication_authorized=False)


def verify_evaluation(endpoint, days):
    """Replay recorded schedules only: no policy forward or new evaluation."""
    from dataclasses import asdict
    from experiments.tiny_overfit_probe_20261006 import new_env
    from vehicle_task_rl.training.teachers import pair_action_index
    from vehicle_task_rl.env.metrics import compute_metrics
    if [x['instance_id'] for x in endpoint['days']] != [x.instance_id for x in days]:
        raise ValueError('Frozen evaluation IDs/order differs')
    total = 0.
    for row, day in zip(endpoint['days'], days):
        actions = row['actions']
        if (row.get('complete') is not True or not math.isfinite(row['makespan']) or row['makespan']>720 or
            len(actions)!=day.n_tasks or any(len(a)!=2 or any(type(i) is not int for i in a) for a in actions) or
            sorted(task for _,task in actions)!=list(range(day.n_tasks))):
            raise ValueError('Complete unique-task 720 schedule required')
        env=new_env(); env.reset(day)
        reward=0.
        for pair in actions:
            _,r,_,_=env.step(pair_action_index(env,tuple(pair))); reward+=r
        metrics=asdict(compute_metrics(env))
        if env.remaining_mask.any() or metrics['makespan']>720 or any(
            not math.isfinite(row[k]) or not math.isclose(row[k],v,rel_tol=1e-8,abs_tol=1e-7) for k,v in metrics.items()):
            raise ValueError('Recorded terminal metrics differ from protected replay')
        if not math.isclose(-reward*p.REWARD_SCALE,row['total_tardiness'],abs_tol=1e-7):
            raise ValueError('Recorded sole tardiness reward differs')
        total+=row['total_tardiness']
    if not math.isfinite(endpoint['total_tardiness']) or not math.isclose(total,endpoint['total_tardiness'],abs_tol=1e-8):
        raise ValueError('Recorded evaluation sum differs')


def worker(root):
    root=Path(root); d=l.diagnostics(root); out=root/'results'/RUN; blocks=0
    reserve=l.read(d/'budget.json')['reserve_seconds']
    stop=lambda:l.elapsed(d)>=LIMIT-reserve or time.time()>=DEADLINE-reserve
    report=dict(seed=SEED,blocks_completed=0)
    try:
        with l.RunLock(out), progress_runtime():
            l.configure_determinism(); torch.set_num_threads(2)
            if not torch.cuda.is_available(): raise RuntimeError('Required CUDA unavailable')
            cfg=l.ExperimentConfig.load(root/'configs/train_day_v2.yaml')
            parent,schema,approval=l.load_frozen_parent(cfg,cfg.checkpoints_dir/'best_validation.pt',PARENT_SHA,'cuda')
            inputs=l.read(d/'input_gate.json')
            training,validation=p.select_pools(l.load_day_instances(cfg.processed_dir,'train'),l.load_day_instances(cfg.processed_dir,'validation'))
            if (inputs['training_ids']!=[x.instance_id for x in training] or inputs['validation_ids']!=[x.instance_id for x in validation] or
                inputs['episode_plan']!=list(p.episode_plan(training,SEED))): raise ValueError('Frozen selection/plan changed')
            protocol={**l.read(d/'protocol_frozen.json'), 'training_ids':inputs['training_ids'],
                'validation_ids':inputs['validation_ids'],'episode_plan':inputs['episode_plan'],
                'parent_sha256':PARENT_SHA,'reward_scale':p.REWARD_SCALE,'shared_on_policy_trajectories':False}
            l.publish_json(out/'protocol.json',protocol)
            identity=dict(parent_hash=PARENT_SHA,protocol_hash=l.sha(out/'protocol.json'),source_hashes=l.read(d/'source_gate.json'),
                dataset_approval=approval,normalization_hash=l.sha(cfg.processed_dir/'normalization.json'),episode_plan=inputs['episode_plan'])
            initial={split:p.evaluate_model(parent,days,schema,stop) for split,days in (('train',training),('validation',validation))}
            ect={split:p.evaluate_ect(days,stop) for split,days in (('train',training),('validation',validation))}
            def log(event,**fields):
                nonlocal blocks
                row=dict(event=event,time_utc=time.time(),elapsed_seconds=l.elapsed(d),**fields)
                with (out/'metrics.jsonl').open('a',encoding='utf-8') as f:
                    import json
                    f.write(json.dumps(l.json_native(row),ensure_ascii=False,allow_nan=False)+'\n')
                if event=='matched_block': blocks=fields['block']
                print(f'{event} block={blocks} elapsed={l.elapsed(d):.1f}',flush=True)
            log('starting_points_verified')
            p.run_seed(parent,training,validation,schema,report,out/str(SEED),root/'checkpoints'/RUN/str(SEED),identity,log=log,should_stop=stop)
            report.update(initial=initial,ect=ect,identity=identity,training_complete=True)
            cursor=l.read(out/str(SEED)/'pair_commit.json')
            report['final_checkpoint_pointers']=cursor['pointers']
            report['final_checkpoint_generations']={n:torch.load(root/'checkpoints'/RUN/str(SEED)/n/'pair-0006.pt',
                map_location='cpu',weights_only=False)['sha256'] for n in NAMES}
            report['endpoint_sha256']=l.sha(out/str(SEED)/'endpoint.json')
            l.publish_json(out/'gain_report.json',report)
        l.publish_json(out/'summary.json',dict(status='worker_complete',complete=False,training_complete=True,
            blocks_completed=blocks,seed=SEED,report_sha256=l.sha(out/'gain_report.json'),
            safety_verified=False,formal_data_modified=False,resume_authorized=False))
        return 0
    except BaseException as exc:
        l.publish_json(out/'summary.json',dict(status='failed',complete=False,training_complete=False,
            blocks_completed=blocks,error=f'{type(exc).__name__}: {exc}',assessment='failed_no_comparison',resume_authorized=False))
        raise


def verify_gain(root):
    root=Path(root); d=root/'diagnostics'/RUN; out=root/'results'/RUN; ck=root/'checkpoints'/RUN/str(SEED)
    summary=l.read(out/'summary.json'); inputs=l.read(d/'input_gate.json')
    if l.sha(out/'gain_report.json')!=summary.get('report_sha256'): raise ValueError('Gain report seal changed')
    report=l.read(out/'gain_report.json'); protocol=l.read(out/'protocol.json'); identity=report['identity']
    if (report.get('seed')!=SEED or report.get('blocks_completed')!=6 or report.get('training_complete') is not True or
        set(report.get('arms',{}))!=set(NAMES) or identity.get('episode_plan')!=inputs['episode_plan'] or
        identity.get('parent_hash')!=PARENT_SHA or identity.get('protocol_hash')!=l.sha(out/'protocol.json') or
        identity.get('source_hashes')!=l.read(d/'source_gate.json') or
        protocol!={**l.read(d/'protocol_frozen.json'),'training_ids':inputs['training_ids'],'validation_ids':inputs['validation_ids'],
            'episode_plan':inputs['episode_plan'],'parent_sha256':PARENT_SHA,'reward_scale':p.REWARD_SCALE,'shared_on_policy_trajectories':False}):
        raise ValueError('Frozen completed six-pair identity required')
    cursor=l.read(out/str(SEED)/'pair_commit.json')
    if cursor['blocks_completed']!=6 or cursor['pointers']!=report['final_checkpoint_pointers']: raise ValueError('Final pair cursor/report differs')
    final=load_pair(out/str(SEED),ck,SEED,identity)
    endpoint=l.read(out/str(SEED)/'endpoint.json')
    if (l.sha(out/str(SEED)/'endpoint.json')!=report['endpoint_sha256'] or endpoint['arms']!=report['arms'] or endpoint['blocks_completed']!=6):
        raise ValueError('Evaluated endpoints not bound to final report')
    parent_path=Path(next(k for k,v in inputs['input_hashes'].items() if v==PARENT_SHA))
    parent=torch.load(parent_path,map_location='cpu',weights_only=False)['model_state']
    if len(parent)!=66 or any(not torch.isfinite(v).all() for v in parent.values()): raise ValueError('Finite66 parent required')
    for n in NAMES:
        arm=report['arms'][n]
        if arm['counts']!=[8]*12 or arm['optimization']['updates']!=6: raise ValueError('Six updates/exposure mismatch')
        pointer=torch.load(ck/n/'pair-0006.pt',map_location='cpu',weights_only=False)
        if pointer['sha256']!=report['final_checkpoint_generations'][n]: raise ValueError('Final generation seal differs')
        if len(final[n]['model_state'])!=66: raise ValueError('Finite66 final required')
        first=load_probe_checkpoint(ck/n/'pair-0000.pt')
        if (first['run']!=RUN or first['seed']!=SEED or first['arm']!=n or first['actor_baseline']!=n or
            first['order_mode']!='random' or first['counts']!=[0]*12 or first['identity']!=identity or
            set(first['model_state'])!=set(parent) or any(not torch.equal(v,first['model_state'][k]) for k,v in parent.items()) or
            first['optimizer_state']['state']): raise ValueError('Initial same BC/fresh Adam identity differs')
    cfg=l.ExperimentConfig.load(root/'configs/train_day_v2.yaml')
    maps={split:{x.instance_id:x for x in l.load_day_instances(cfg.processed_dir,split)} for split in ('train','validation')}
    for label, endpoints in [('BC',report['initial']),('ECT',report['ect']),*[(n,report['arms'][n]) for n in NAMES]]:
        for split,ids in (('train',inputs['training_ids']),('validation',inputs['validation_ids'])):
            e=endpoints[split]
            if [x['instance_id'] for x in e['days']]!=ids or not math.isfinite(e['total_tardiness']) or e['total_tardiness']<0:
                raise ValueError('Finite frozen evaluation day identity required')
            verify_evaluation(e,[maps[split][i] for i in ids])
    import json
    metrics=[json.loads(x) for x in (out/'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    records=[x for x in metrics if x['event']=='matched_block']
    if [x['block'] for x in records]!=list(range(1,7)): raise ValueError('Six complete atomic blocks required')
    for block,row in enumerate(records,1):
        for n in NAMES:
            x=row['arms'][n]
            expected_ids=[inputs['training_ids'][i] for i in inputs['episode_plan'][(block-1)*16:block*16]]
            if (x['day_ids']!=expected_ids or x['counts']!=expected_counts(block,identity) or x['updates']!=1 or
                len(x['optimization'])!=1 or len(x['rollout_tardiness'])!=16 or any(not math.isfinite(v) or v<0 for v in x['rollout_tardiness'])):
                raise ValueError('Complete rollout/optimization block differs')
            opt=x['optimization'][0]
            if opt['progress_balanced_order']!=0 or any(not math.isfinite(v) for v in opt.values()): raise ValueError('Original random finite optimizer metrics required')
            if sum(opt['unique_progress_'+str(q)] for q in range(4))!=opt['unique_optimized_transitions']: raise ValueError('Progress exposure reconciliation')
    return report


def publication_budget(d, *, extra_reserve):
    if not math.isfinite(extra_reserve) or extra_reserve<1800: raise ValueError('Adequate root tail reserve required')
    state=l.read(d/'budget.json')
    if extra_reserve<state['reserve_seconds']: raise ValueError('Root tail reserve below latest safety snapshot requirement')
    if state['epoch']!=EPOCH or state['deadline']!=DEADLINE or state['session_start_utc'] is not None:
        raise ValueError('Original closed continuous ledger required')
    value=max(l.elapsed(d),state['elapsed_seconds'],time.time()-EPOCH)+extra_reserve
    state.update(elapsed_seconds=value,complete=False); l.publish_json(d/'budget.json',state)
    if value>=LIMIT or time.time()+extra_reserve>=DEADLINE: raise TimeoutError('Root continuous publication budget exhausted')
    return value


def verify_exit_binding(d, prefix, info, *, coordinator_pid):
    l.require_clean_exit(info)
    identity=l.read(Path(d)/f'{prefix}_identity.json'); ack=l.read(Path(d)/f'{prefix}_ack.json')
    token=identity.get('token')
    if (type(identity.get('pid')) is not int or identity['pid']<=0 or identity['pid']!=info.get('owner_pid') or
        identity.get('supervisor_pid')!=coordinator_pid or type(identity.get('launcher_pid')) is not int or
        identity['launcher_pid']<=0 or len({identity['pid'],identity['launcher_pid'],coordinator_pid})!=3 or
        not isinstance(token,str) or len(token)!=32 or ack!=dict(pid=identity['pid'],token=token)):
        raise ValueError('Actual exit/launcher/coordinator nonce ACK binding mismatch')


def finalize(root, *, observed_session, observed_pid, observed_returncode, extra_reserve):
    with runtime():
        return _finalize(root,observed_session=observed_session,observed_pid=observed_pid,
            observed_returncode=observed_returncode,extra_reserve=extra_reserve)


def _finalize(root, *, observed_session, observed_pid, observed_returncode, extra_reserve):
    root=Path(root); d=root/'diagnostics'/RUN; out=root/'results'/RUN; started=time.time()
    if type(observed_returncode) is not int or observed_returncode!=0 or type(observed_session) is not int or observed_session<=0:
        raise ValueError('Root actual coordinator session exit0 required')
    if l.read(d/'coordinator_session.json')!=dict(session_id=observed_session,actual_pid=observed_pid): raise ValueError('Observed coordinator identity differs')
    terminal=l.read(d/'coordinator_terminal.json')
    if terminal['pid']!=observed_pid or terminal['returncode']!=0: raise ValueError('Coordinator terminal identity differs')
    verify_exit_binding(d,'worker',l.read(d/'owner_exit.json'),coordinator_pid=observed_pid)
    verify_exit_binding(d,'full',l.read(d/'full_gate.json'),coordinator_pid=observed_pid)
    if any(x.exists() for x in (d/'coordinator.claim',d/'supervisor.claim',out/'run.lock',out/'run.lock.claim')): raise ValueError('Owned locks/claims remain')
    row=l.read(out/'summary.json')
    if row.get('status')!='pending_coordinator_exit' or row.get('safety_verified') is not True or row.get('formal_data_modified') is not False:
        raise ValueError('Safe pending worker required')
    def check():
        if time.time()>=DEADLINE or time.time()-started+5>extra_reserve or l.elapsed(d)>=LIMIT:
            raise TimeoutError('Root actual publication tail exhausted')
    try:
        reserve=publication_budget(d,extra_reserve=extra_reserve); check()
        report=verify_gain(root)
        for a,b in (('pre_full_baseline.json','post_full_baseline.json'),('post_full_baseline.json','post_worker_baseline.json')):
            l.require_baseline(l.read(d/a),l.read(d/b))
        current,_=l.capture_baseline(root); l.require_baseline(l.read(d/'pre_full_baseline.json'),current)
        inputs=l.read(d/'input_gate.json')
        if l.hashes([Path(x) for x in inputs['input_hashes']])!=inputs['input_hashes'] or l.hashes(source_paths(root))!=l.read(d/'source_gate.json'):
            raise ValueError('Root input/source changed')
        aggregate=gain_comparisons(report); check()
        state=l.read(d/'budget.json'); actual=max(reserve,time.time()-EPOCH+5)
        state.update(elapsed_seconds=actual,complete=True,status='complete'); l.publish_json(d/'budget.json',state); check()
        row.update(complete=True,training_complete=True,owner_exit_verified=True,coordinator_exit_verified=True,
            status='complete',assessment='single_seed_short_gain_validation',aggregate=aggregate,elapsed_seconds=actual,
            stable_gain_claim=False,causal_claim=False,convergence_claim=False,generalization_claim=False,resume_authorized=False)
        l.publish_json(out/'summary.json',row); check()
        return dict(complete=True,elapsed_seconds=actual,blocks=6,seed=SEED)
    except BaseException as exc:
        row.pop('aggregate',None); row.update(status='failed_closure',complete=False,error=str(exc),assessment='failed_no_comparison')
        l.publish_json(out/'summary.json',row)
        state=l.read(d/'budget.json'); state.update(elapsed_seconds=max(state['elapsed_seconds'],time.time()-EPOCH+5),complete=False,status='failed')
        l.publish_json(d/'budget.json',state); raise


def requires_runtime(mode): return owned.requires_runtime(mode)


def owned_failure_cleanup(d, prefix):
    """Private one-shot launch cleanup evidence, never an ambient PID table."""
    path=Path(d)/f'{prefix}_cleanup.json'
    if not path.is_file(): return False
    proof=l.read(path)
    return (proof.get('failed') is True and proof.get('launcher_exited') is True and
            proof.get('descendants_exited') is True and type(proof.get('active_processes')) is int and
            proof['active_processes']==0)


def launch_owned(root, *, prefix, args, timeout, logdir):
    if timeout<=0: raise TimeoutError('Owned launch deadline')
    d=Path(root)/'diagnostics'/RUN; token=uuid.uuid4().hex
    with (logdir/f'{prefix}_stdout.log').open('x',encoding='utf-8') as out,(logdir/f'{prefix}_stderr.log').open('x',encoding='utf-8') as err:
        return owned.execute_owned(root,[sys.executable,'-B','-u','-m','experiments.ppo_actor_baseline_gain_20261010',
            '--mode',prefix,'--token',token,'--supervisor',str(os.getpid()),*args],out=out,err=err,
            identity=d/f'{prefix}_identity.json',ack=d/f'{prefix}_ack.json',token=token,timeout=timeout,
            cleanup_path=d/f'{prefix}_cleanup.json')


def main(argv=None):
    parser=argparse.ArgumentParser(); parser.add_argument('--mode',choices=('targeted-launch','targeted_final','full','worker'),required=True)
    parser.add_argument('--token'); parser.add_argument('--supervisor',type=int); args=parser.parse_args(argv)
    root=Path(__file__).resolve().parents[1]; d=root/'diagnostics'/RUN
    if args.mode=='targeted-launch':
        source=l.hashes(source_paths(root)); info=launch_owned(root,prefix='targeted_final',args=[],timeout=min(3600,7200-l.elapsed(d)),logdir=d)
        after=l.hashes(source_paths(root)); l.publish_json(d/'targeted_gate.json',dict(**info,source_hashes=source,source_after=after))
        l.require_clean_exit(info)
        if source!=after: raise ValueError('Sources changed in targeted tests')
        return 0
    l.handshake(d,args.mode,args.token,args.supervisor)
    if requires_runtime(args.mode):
        with runtime(): return worker(root)
    import pytest
    files=[str(x.relative_to(root)) for x in source_paths(root) if x.parent==root/'tests/day'] if args.mode=='targeted_final' else ['tests']
    return pytest.main([*files,'-q','-ra','--basetemp='+str(d/(args.mode+'_tmp')),'-p','no:cacheprovider'])


if __name__=='__main__': raise SystemExit(main())
