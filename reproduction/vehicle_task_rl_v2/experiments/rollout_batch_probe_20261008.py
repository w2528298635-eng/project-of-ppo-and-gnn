"""Matched complete-day exposure, same BC weights, 4-versus-16 day PPO batches.

Only final checkpoints are compared. This is a one-seed mechanism diagnostic,
not a fresh holdout, convergence, or a demonstrated stable PPO improvement.
"""
import time
_ENTRY_STARTED_UTC=time.time()
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import copy
import json
import math
from pathlib import Path
from dataclasses import asdict

import numpy as np
import torch

from experiments.critic_probe.runner import atomic_json, load_probe_checkpoint, save_probe_checkpoint
from experiments.critic_probe.trajectory import REWARD_SCALE, sha
from experiments.curriculum_probe_20261007 import validate_optimization
from experiments.tiny_overfit_probe_20261006 import rollout, make_ppo
from vehicle_task_rl.algorithms.ppo import RolloutBuffer
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.synthetic.budget import RunBudget
from vehicle_task_rl.training.teachers import dispatch_schedule
from experiments.two_case_probe_20261007 import GuardedRunLock

RUN='rollout_batch_probe_20261008'
SEED=20261008
LIMIT=7200
NAMES=('four','sixteen')
BATCHES={'four':4,'sixteen':16}
CLOSING_ALLOWANCE=30.


def select_pools(training, validation):
    pools=[]
    for source,split,count in ((training,DatasetSplit.TRAIN,4),(validation,DatasetSplit.VALIDATION,2)):
        if (not source or any(d.split!=split for d in source)
                or len({d.instance_id for d in source})!=len(source)
                or any(d.n_tasks not in (60,80,100) for d in source)):
            raise ValueError('Only distinct frozen training/validation days may enter their pools')
        selected=[]
        for scale in (60,80,100):
            group=sorted((d for d in source if d.n_tasks==scale),key=lambda d:d.instance_id)
            if len(group)<count:
                raise ValueError('Insufficient balanced-scale pool')
            selected.extend(group[:count])
        pools.append(tuple(selected))
    if {d.instance_id for d in pools[0]} & {d.instance_id for d in pools[1]}:
        raise ValueError('Training/validation IDs overlap')
    return tuple(pools)


def episode_plan(bank):
    if len(bank)!=12 or len({d.instance_id for d in bank})!=12 or any(d.split!=DatasetSplit.TRAIN for d in bank):
        raise ValueError('Plan requires twelve distinct train days')
    rng=np.random.default_rng(SEED)
    return tuple(int(i) for _ in range(8) for i in rng.permutation(12))


def group_plan(plan, count):
    if count not in (4,16) or not plan or len(plan)%count:
        raise ValueError('No partial batch or foreign batch size')
    return tuple(tuple(plan[i:i+count]) for i in range(0,len(plan),count))


def make_arms(parent, schema, should_stop=lambda:False):
    arms={}
    for name in NAMES:
        model=copy.deepcopy(parent)
        for p in model.parameters():
            p.requires_grad_(True)
            p.grad=None
        optimizer,ppo=make_ppo(model,schema,should_stop)
        arms[name]={'model':model,'optimizer':optimizer,'ppo':ppo,'counts':[0]*12}
    return arms


def _seed_owned(model, seed):
    torch.random.default_generator.manual_seed(seed)
    p=next(model.parameters())
    if p.is_cuda:
        with torch.cuda.device(p.device): torch.cuda.manual_seed(seed)


def collect_days(model, bank, schema, indices, *, ordinal, should_stop=lambda:False):
    if (type(ordinal) is not int or ordinal<0 or not indices
            or any(type(i) is not int or not 0<=i<len(bank) for i in indices)
            or any(bank[i].split!=DatasetSplit.TRAIN for i in indices)):
        raise ValueError('Rollout accepts only valid complete train-day indices')
    model.eval()
    buffer,rows=RolloutBuffer(),[]
    for offset,index in enumerate(indices):
        if should_stop(): raise TimeoutError('Before complete day')
        _seed_owned(model,SEED+100000+ordinal+offset)
        rows.append(rollout(model,bank[index],schema,deterministic=False,
                            buffer=buffer,should_stop=should_stop))
    if len(buffer)!=sum(bank[i].n_tasks for i in indices) or sum(e.done for e in buffer.entries)!=len(indices):
        raise ValueError('Incomplete-day PPO buffer')
    if should_stop(): raise TimeoutError('Complete buffer exceeded deadline')
    buffer.finish(1.,.95)
    return buffer,rows


def train_block(arms, bank, schema, indices, *, ordinal, should_stop=lambda:False):
    if set(arms)!=set(NAMES) or len(indices)!=16 or type(ordinal) is not int or ordinal<0 or ordinal%16:
        raise ValueError('Only matched sixteen-day boundaries may commit')
    saved={n:(copy.deepcopy(a['model'].state_dict()),copy.deepcopy(a['optimizer'].state_dict()),
              list(a['counts']),a['model'].training) for n,a in arms.items()}
    devices=sorted({int(next(a['model'].parameters()).device.index or 0)
                    for a in arms.values() if next(a['model'].parameters()).is_cuda})
    try:
        with torch.random.fork_rng(devices=devices):
            result={}
            for n in NAMES:
                arm=arms[n]; size=BATCHES[n]
                records,rows=[],[]
                for start in range(0,16,size):
                    if should_stop(): raise TimeoutError('Before optimization batch')
                    subset=indices[start:start+size]
                    buffer,batch_rows=collect_days(arm['model'],bank,schema,subset,
                        ordinal=ordinal+start,should_stop=should_stop)
                    _seed_owned(arm['model'],SEED+1000000+ordinal+start)
                    arm['model'].train()
                    stats=arm['ppo'].update(buffer)
                    if should_stop(): raise TimeoutError('Optimization batch interrupted')
                    validate_optimization(stats,arm['model'],len(buffer))
                    records.append(stats); rows.extend(batch_rows)
                    for i in subset: arm['counts'][i]+=1
                result[n]={'updates':len(records),'transitions':sum(bank[i].n_tasks for i in indices),
                    'optimization':records,'day_ids':[r['instance_id'] for r in rows],
                    'rollout_tardiness':[r['total_tardiness'] for r in rows],
                    'counts':list(arm['counts'])}
            if should_stop(): raise TimeoutError('Before matched block commit')
            if arms['four']['counts']!=arms['sixteen']['counts']:
                raise ValueError('Exposure diverged')
            return result
    except BaseException as error:
        for n,a in arms.items():
            weights,opt,counts,mode=saved[n]
            a['model'].load_state_dict(weights,strict=True)
            a['optimizer'].load_state_dict(opt)
            a['optimizer'].zero_grad(set_to_none=True)
            a['counts']=counts; a['model'].train(mode)
        if isinstance(error,TimeoutError): return None
        raise


def assess(*, complete, initial, final):
    if not complete: return 'partial_no_comparison'
    if min(final.values())>=initial: return 'no_ppo_gain'
    if final['sixteen']<final['four']: return 'sixteen_lower_single_seed'
    if final['four']<final['sixteen']: return 'four_lower_single_seed'
    return 'tie_with_gain_single_seed'


def publish_pair(results, checkpoints, arms, block, identity):
    if set(arms)!=set(NAMES) or type(block) is not int or block<0:
        raise ValueError('Invalid paired checkpoint')
    pointers={}
    for name in NAMES:
        a=arms[name]; file=f'pair-{block:04d}.pt'; path=Path(checkpoints)/name/file
        if path.exists(): raise ValueError('Immutable pair already exists')
        state={'run':RUN,'arm':name,'blocks_completed':block,'counts':list(a['counts']),
            'model_state':a['model'].state_dict(),'optimizer_state':a['optimizer'].state_dict(),
            'identity':identity,'resume_authorized':False}
        if any(not torch.isfinite(v).all() for v in state['model_state'].values()):
            raise ValueError('Nonfinite paired checkpoint')
        save_probe_checkpoint(path,state)
        pointers[name]={'file':file,'sha256':sha(path)}
    atomic_json(Path(results)/'pair_commit.json',{'blocks_completed':block,'pointers':pointers})


def load_pair(results, checkpoints, identity):
    manifest=json.loads((Path(results)/'pair_commit.json').read_text(encoding='utf-8'))
    block=manifest['blocks_completed']
    if type(block) is not int or block<0 or set(manifest['pointers'])!=set(NAMES):
        raise ValueError('Invalid committed pair')
    states={}
    for n in NAMES:
        row=manifest['pointers'][n]
        if row['file']!=f'pair-{block:04d}.pt': raise ValueError('Foreign pair filename')
        path=Path(checkpoints)/n/row['file']
        if sha(path)!=row['sha256']: raise ValueError('Pair pointer hash mismatch')
        s=load_probe_checkpoint(path)
        if (sha(path)!=row['sha256'] or s['run']!=RUN or s['arm']!=n
                or s['blocks_completed']!=block or s['identity']!=identity or s['resume_authorized']
                or any(not torch.isfinite(v).all() for v in s['model_state'].values())):
            raise ValueError('Pair identity mismatch')
        states[n]=s
    if states['four']['counts']!=states['sixteen']['counts']:
        raise ValueError('Pair exposure mismatch')
    return states


def ready_budget(path):
    path=Path(path)
    if not path.is_file(): raise ValueError('Missing cumulative preparation budget')
    budget=RunBudget(path,LIMIT)
    if budget.state['session_start_utc'] is not None or budget.elapsed_seconds()>=LIMIT-600:
        raise ValueError('Budget active/exhausted; never reset or overlap')
    return budget


class MeteredRunLock(GuardedRunLock):
    """Owner-gated metering, active through lock release; old helpers stay unchanged."""
    def __init__(self,results,budget_path,started_utc):
        super().__init__(results)
        self.budget_path,self.started_utc=budget_path,started_utc
        self.closure_error=None

    def __enter__(self):
        super().__enter__()
        try:
            if not math.isfinite(self.started_utc) or self.started_utc>time.time():
                raise ValueError('Invalid pre-import accounting boundary')
            self.meter=ready_budget(self.budget_path)
            self.meter.begin_session()
            # Add imports/startup to this interval, never subtract previous consumption.
            self.meter.state['session_start_utc']=self.started_utc
            self.meter._write()
            return self
        except BaseException:
            super().__exit__(None,None,None)
            raise

    def __exit__(self,*args):
        try:
            return super().__exit__(*args)
        except BaseException as exc:
            # A failed release cannot authorize comparison; main publishes failure.
            self.closure_error=exc
            return False


def reconcile_summary(summary,*,terminal=False,budget_closed=False,lock_remaining=True,
                      elapsed_seconds=0.,error=False):
    row=copy.deepcopy(summary)
    arms=row.get('arms',{})
    matched=(set(arms)==set(NAMES) and all(a.get('counts')==[8]*12 for a in arms.values()))
    complete=(terminal and not error and row.get('status')=='matched_exposure_limit'
        and row.get('training_complete') is True and row.get('blocks_completed')==6
        and row.get('target_blocks')==6 and matched and row.get('safety_verified') is True
        and row.get('formal_data_modified') is False and budget_closed and not lock_remaining
        and math.isfinite(elapsed_seconds) and 0<=elapsed_seconds<LIMIT)
    row.update(complete=bool(complete),budget_closed=budget_closed,
               lock_remaining=lock_remaining,elapsed_seconds=elapsed_seconds,
               assessment='pending_closure' if not terminal else 'rejected_no_comparison')
    if complete:
        row['assessment']=assess(complete=True,initial=row['initial']['validation']['total_tardiness'],
            final={n:a['validation']['total_tardiness'] for n,a in arms.items()})
    elif terminal:
        if elapsed_seconds>=LIMIT: row['status']='budget_exceeded'
        elif row['status']=='matched_exposure_limit': row['status']='failed_closure'
    else:
        row['status']='closing'
    return row


def close_and_publish(summary,budget,results,error):
    """Charge conservative terminal I/O before closed-state publication.

    Parent supervision must also confirm process exit; this is not a guarantee
    against arbitrary disk stalls or a crash during terminal publication.
    """
    if budget.state['session_start_utc'] is None:
        raise ValueError('Terminal publication requires the owned active meter')
    started=time.perf_counter()
    budget.state['elapsed_seconds']=budget.elapsed_seconds()+CLOSING_ALLOWANCE
    budget.state['session_start_utc']=None
    budget._write()
    row=reconcile_summary(summary,terminal=True,error=error,budget_closed=True,
        lock_remaining=(Path(results)/'run.lock').exists(),elapsed_seconds=budget.elapsed_seconds())
    row['accounting_boundary']='pre-heavy-import startup through lock release, plus 30s terminal I/O allowance'
    row['terminal_io_allowance_seconds']=CLOSING_ALLOWANCE
    atomic_json(Path(results)/'summary.json',row)
    tail=time.perf_counter()-started
    if tail>CLOSING_ALLOWANCE:
        # One bounded corrective publication; never retry training or claim success.
        budget.state['elapsed_seconds']+=tail-CLOSING_ALLOWANCE+CLOSING_ALLOWANCE
        budget._write()
        row.update(status='terminal_io_allowance_exceeded',terminal_io_seconds=tail)
        row=reconcile_summary(row,terminal=True,error=True,budget_closed=True,
            lock_remaining=(Path(results)/'run.lock').exists(),elapsed_seconds=budget.elapsed_seconds())
        atomic_json(Path(results)/'summary.json',row)
    return row


def evaluate_model(model, days, schema, should_stop=lambda:False):
    if not days or any(d.split==DatasetSplit.TEST for d in days):
        raise ValueError('This mechanism probe never evaluates test days')
    mode=model.training; started=time.perf_counter()
    try:
        model.eval()
        rows=[rollout(model,d,schema,deterministic=True,should_stop=should_stop) for d in days]
        if should_stop(): raise TimeoutError('Evaluation incomplete')
        return {'days':rows,'total_tardiness':sum(r['total_tardiness'] for r in rows),
                'evaluation_seconds':time.perf_counter()-started}
    finally:
        model.train(mode)


def evaluate_ect(days, should_stop=lambda:False):
    if not days or any(d.split==DatasetSplit.TEST for d in days):
        raise ValueError('This mechanism probe never evaluates test days')
    rows=[]; started=time.perf_counter()
    class BudgetEnv(VehicleTaskEnv):
        def step(self,index):
            if should_stop(): raise TimeoutError('ECT evaluation incomplete')
            return super().step(index)
    for day in days:
        if should_stop(): raise TimeoutError('ECT evaluation incomplete')
        env=BudgetEnv(0,reward_scale_min=REWARD_SCALE,day_horizon_min=720)
        schedule=dispatch_schedule(day,'ect',env_factory=lambda:env)
        m=compute_metrics(env)
        if env.remaining_mask.any() or m.makespan>720 or len(schedule.action_pairs)!=day.n_tasks:
            raise ValueError('ECT complete-day identity failed')
        rows.append({'instance_id':day.instance_id,**asdict(m),'complete':True,
                     'actions':schedule.action_pairs,'guard_seconds':env.guard_seconds})
    if should_stop(): raise TimeoutError('ECT evaluation incomplete')
    return {'days':rows,'total_tardiness':sum(r['total_tardiness'] for r in rows),
            'evaluation_seconds':time.perf_counter()-started}


def main(argv=None):
    import argparse
    import shutil
    from experiments.critic_probe.runner import capture_identity,check_fresh
    from experiments.critic_probe.trajectory import configure_determinism,load_frozen_parent
    from experiments.critic_warmup_probe import FORMAL_CONFIG
    from experiments.tiny_overfit_probe_20261006 import file_hashes
    from vehicle_task_rl.config import ExperimentConfig
    from vehicle_task_rl.synthetic.day_audit import load_day_instances

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args=parser.parse_args(argv)
    root=Path(__file__).resolve().parents[1]
    diagnostics=root/'diagnostics'/RUN
    budget=ready_budget(diagnostics/'compute_budget.json')
    results,checkpoints,snapshots=[root/f/RUN for f in ('results','checkpoints','snapshots')]
    for p in (results,checkpoints,snapshots):
        if p.resolve()!=p.absolute() or not p.resolve().is_relative_to(root):
            raise ValueError('Output path escape/alias')
    own=[Path(__file__),root/'tests/day/test_rollout_batch_probe.py']
    source=None
    check_fresh(results,checkpoints,snapshots=snapshots)
    summary={'run':RUN,'status':'running','complete':False,'safety_verified':False,
        'blocks_completed':0,'target_blocks':6,'seed':SEED,'repeated_BC':False,
        'convergence_claim':False,'generalization_claim':False,'stable_ppo_gain_claim':False,
        'comparison_basis':'same final train-day exposure; batching only; constant shared lr/entropy',
        'test_days_read':False,'resume_authorized':False,'budget_path':str(budget.path),
        'limit_seconds':LIMIT}
    before=prior_before=None; parent_weights=None; reports=None; error=None
    protected_config={**FORMAL_CONFIG,'project_root':str(root)}

    def prior_paths():
        return [p for f in ('results','checkpoints') for p in (root/f).rglob('*')
                if p.is_file() and not p.is_relative_to(root/f/RUN)]+[
            p for p in (root/'experiments').rglob('*.py') if p!=Path(__file__)]

    def log(event,**fields):
        record={'event':event,'time_utc':time.time(),'elapsed_seconds':budget.elapsed_seconds(),**fields}
        with (results/'metrics.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
        print(json.dumps(record,ensure_ascii=False,allow_nan=False),flush=True)

    entered_utc=_ENTRY_STARTED_UTC if __name__=='__main__' else time.time()
    with MeteredRunLock(results,diagnostics/'compute_budget.json',entered_utc) as lock:
        budget=lock.meter
        reserve=600.
        stop=lambda:budget.elapsed_seconds()>=LIMIT-reserve
        try:
            check_fresh(results,checkpoints,snapshots=snapshots)
            source=file_hashes(own)
            gate=json.loads((diagnostics/'launch_gate.json').read_text(encoding='utf-8'))
            if (len(source)!=2 or gate.get('source_hashes')!=source or
                    any(gate.get(k)!=0 for k in ('baseline_exit_code','targeted_exit_code','full_exit_code'))
                    or gate.get('review_critical')!=0 or gate.get('review_important')!=0):
                raise ValueError('Fresh passing regression/review gate required')
            atomic_json(results/'summary.json',summary)
            log('startup',pid=os.getpid(),lock_owner=lock.owner,preparation_seconds=budget.state['elapsed_seconds'])
            audit_begin=time.perf_counter()
            before=capture_identity(protected_config); prior_before=file_hashes(prior_paths())
            reserve=max(600.,1.5*(time.perf_counter()-audit_begin)+120.)
            snapshots.mkdir(parents=True,exist_ok=True)
            for p in own: shutil.copy2(p,snapshots/p.name)
            atomic_json(snapshots/'source_before.json',source)
            atomic_json(snapshots/'protected_before.json',before)
            atomic_json(snapshots/'prior_before.json',prior_before)
            if stop(): raise TimeoutError('Insufficient budget after startup audit')
            cfg=ExperimentConfig.load(root/'configs/train_day_v2.yaml')
            parent_path=cfg.checkpoints_dir/'best_validation.pt'
            configure_determinism(); torch.set_num_threads(2)
            if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
            parent,schema,approval=load_frozen_parent(cfg,parent_path,FORMAL_CONFIG['parent_hash'],args.device)
            parent_weights={k:v.detach().cpu().clone() for k,v in parent.state_dict().items()}
            training,validation=select_pools(load_day_instances(cfg.processed_dir,'train'),
                                             load_day_instances(cfg.processed_dir,'validation'))
            plan=episode_plan(training)
            protocol={'training_ids':[d.instance_id for d in training],
                'validation_ids':[d.instance_id for d in validation], 'episode_plan':plan,
                'per_arm_complete_days':[8]*12,'seed':SEED,'batch_days':BATCHES,
                'parent_hash':FORMAL_CONFIG['parent_hash'],'reward_scale':REWARD_SCALE,
                'gamma':1.,'gae_lambda':.95,'learning_rate':3e-5,'entropy_coefficient':.01,
                'clip_ratio':.2,'value_coefficient':.5,'max_grad_norm':.5,'optimization_epochs':4,
                'minibatch_size':32,'target_kl':.02,'checkpoint_selection':'final only'}
            atomic_json(results/'protocol.json',protocol)
            identity={'parent_hash':FORMAL_CONFIG['parent_hash'],'protocol_hash':sha(results/'protocol.json'),
                'source_hashes':source,'dataset_approval':approval,
                'normalization_hash':sha(cfg.processed_dir/'normalization.json')}
            arms=make_arms(parent,schema,stop)
            if any(not torch.equal(v.detach().cpu(),parent_weights[k])
                   for a in arms.values() for k,v in a['model'].state_dict().items()):
                raise ValueError('BC starting weights differ')
            publish_pair(results,checkpoints,arms,0,identity)
            initial={'train':evaluate_model(parent,training,schema,stop),
                     'validation':evaluate_model(parent,validation,schema,stop)}
            ect={'train':evaluate_ect(training,stop),'validation':evaluate_ect(validation,stop)}
            log('starting_points_verified',train_tardiness=initial['train']['total_tardiness'],
                validation_tardiness=initial['validation']['total_tardiness'],reserve_seconds=reserve,
                train_days=12,validation_days=6,model_tensors=len(parent_weights))
            totals={n:{'updates':0,'optimized_transitions':0,'unique_optimized_transitions':0,
                       'ppo_minibatches':0,'kl_early_stops':0,'partial_coverage_updates':0} for n in NAMES}
            for block,indices in enumerate(group_plan(plan,16),1):
                if stop(): break
                started=time.perf_counter()
                stats=train_block(arms,training,schema,indices,ordinal=(block-1)*16,should_stop=stop)
                if stats is None:
                    log('block_rolled_back',next_block=block); break
                publish_pair(results,checkpoints,arms,block,identity)
                summary['blocks_completed']=block
                for n,row in stats.items():
                    totals[n]['updates']+=row['updates']
                    for opt in row['optimization']:
                        for k in ('optimized_transitions','unique_optimized_transitions','ppo_minibatches'):
                            totals[n][k]+=int(opt[k])
                        totals[n]['kl_early_stops']+=int(opt['kl_early_stop'])
                        totals[n]['partial_coverage_updates']+=int(opt['optimization_coverage']<1)
                log('matched_block',block=block,block_seconds=time.perf_counter()-started,arms=stats)
            complete=summary['blocks_completed']==6
            if complete and any(a['counts']!=[8]*12 for a in arms.values()):
                raise ValueError('Final exposure not matched')
            if stop(): raise TimeoutError('Final evaluation lacks reserved work time')
            reports={n:{'train':evaluate_model(a['model'],training,schema,stop),
                        'validation':evaluate_model(a['model'],validation,schema,stop),
                        'counts':a['counts'],'optimization':totals[n]} for n,a in arms.items()}
            loaded=load_pair(results,checkpoints,identity)
            for n,a in arms.items():
                if any(not torch.equal(v.detach().cpu(),loaded[n]['model_state'][k].cpu())
                       for k,v in a['model'].state_dict().items()):
                    raise ValueError('Published endpoint differs from evaluated model')
            if any(not torch.equal(v.detach().cpu(),parent_weights[k]) for k,v in parent.state_dict().items()):
                raise ValueError('Frozen BC reference changed')
            summary.update(status='matched_exposure_limit' if complete else 'partial',
                training_complete=complete,initial=initial,ect=ect,arms=reports,
                assessment='pending_closure')
            log('comparison_finished',blocks_completed=summary['blocks_completed'],
                validation_final={n:r['validation']['total_tardiness'] for n,r in reports.items()})
        except BaseException as exc:
            error=exc
            summary.update(status='partial_time_limit' if isinstance(exc,TimeoutError) else 'failed',
                error=f'{type(exc).__name__}: {exc}',training_complete=False)
            log('work_stopped',error=summary['error'])
        finally:
            try:
                after=capture_identity(protected_config); prior_after=file_hashes(prior_paths())
                own_after=file_hashes(own)
                atomic_json(snapshots/'source_after.json',own_after)
                atomic_json(snapshots/'protected_after.json',after)
                atomic_json(snapshots/'prior_after.json',prior_after)
                if before is None or prior_before is None or before!=after or prior_before!=prior_after or source!=own_after:
                    raise ValueError('Old/source identity changed or baseline unavailable')
                atomic_json(results/'safety_audit.json',{'unchanged':True,'formal_source_files':154,
                    'protected_files':1321,'parent_files':21,'frozen_data_files':2223,
                    'old_formal_artifacts':len(after['old_artifacts']),'prior_files':len(prior_after),
                    'formal_data_modified':False,'source_after_sha256':sha(snapshots/'source_after.json')})
                summary.update(safety_verified=True,formal_data_modified=False,
                    source_after_sha256=sha(snapshots/'source_after.json'))
            except BaseException as exc:
                summary.update(status='safety_failed',safety_verified=False,safety_error=f'{type(exc).__name__}: {exc}')
                error=error or exc
            pending=reconcile_summary(summary,elapsed_seconds=budget.elapsed_seconds())
            atomic_json(results/'summary.json',pending)
    if lock.closure_error is not None:
        error=error or lock.closure_error
        summary.update(status='lock_cleanup_failed',lock_cleanup_error=str(lock.closure_error))
    summary=close_and_publish(summary,budget,results,error is not None)
    return 0 if summary['complete'] else 1


if __name__=='__main__':
    raise SystemExit(main())
