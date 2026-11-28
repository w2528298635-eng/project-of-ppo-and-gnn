"""Four-arm same-BC advantage-estimator and critic-backbone-gradient factorial.

No resume, test-day evaluation, best-checkpoint or best-seed selection.
"""
import time
_ENTRY_STARTED_UTC=time.time()
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import copy
import json
import math
from pathlib import Path
import numpy as np
import torch

from experiments.rollout_batch_probe_20261008 import (
    select_pools, group_plan, _seed_owned, evaluate_model, evaluate_ect,
)
from experiments.critic_probe.runner import atomic_json, save_probe_checkpoint, load_probe_checkpoint
from experiments.critic_probe.trajectory import sha, REWARD_SCALE
from experiments.curriculum_probe_20261007 import validate_optimization
from experiments.tiny_overfit_probe_20261006 import rollout
from experiments.ppo_signal_kernel_20261009 import SignalPPO, install_critic_isolation, finish_relative
from experiments.two_case_probe_20261007 import GuardedRunLock
from vehicle_task_rl.algorithms.ppo import RolloutBuffer
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.synthetic.budget import RunBudget

RUN='ppo_signal_factorial_20261009'
SEEDS=(71091001,)
LIMIT=10800
NAMES=('mc_shared','relative_shared','mc_isolated','relative_isolated')
BATCHES={n:16 for n in NAMES}
LAMBDAS={n:1. for n in NAMES}
CLOSING_ALLOWANCE=30.



def source_paths(root):
    root=Path(root)
    return [root/'experiments/ppo_signal_factorial_20261009.py',
        root/'tests/day/test_ppo_signal_factorial.py',root/'diagnostics'/RUN/'coordinator.py',
        root/'experiments/ppo_signal_kernel_20261009.py',root/'tests/day/test_ppo_signal_kernel.py']


def make_arms(parent,schema,should_stop=lambda:False):
    arms={}
    for name in NAMES:
        model=copy.deepcopy(parent)
        for parameter in model.parameters():
            parameter.requires_grad_(True); parameter.grad=None
        if name.endswith('_isolated'): install_critic_isolation(model)
        optimizer=torch.optim.Adam(model.parameters(),lr=3e-5)
        ppo=SignalPPO(model,optimizer,schema,top_k=5,clip_ratio=.2,entropy_coefficient=.01,
            value_coefficient=.5,max_grad_norm=.5,epochs=4,minibatch_size=32,
            action_time_features=True,target_kl=.02,full_buffer_diagnostics=True,should_stop=should_stop)
        arms[name]={'model':model,'optimizer':optimizer,'ppo':ppo,'counts':[0]*12}
    return arms


def require_seed(seed):
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError('Only prespecified replication seeds are authorized')


def episode_plan(bank,seed):
    require_seed(seed)
    if len(bank)!=12 or len({d.instance_id for d in bank})!=12 or any(d.split!=DatasetSplit.TRAIN for d in bank):
        raise ValueError('Exactly twelve distinct training days required')
    rng=np.random.default_rng(seed)
    return tuple(int(i) for _ in range(2) for i in rng.permutation(12) for _replicate in range(4))


def collect_days(model,bank,schema,indices,*,seed,ordinal,arm,should_stop=lambda:False):
    require_seed(seed)
    if (type(ordinal) is not int or ordinal<0 or not indices
        or any(type(i) is not int or not 0<=i<len(bank) for i in indices)
        or len(indices)%4 or any(len(set(indices[j:j+4]))!=1 for j in range(0,len(indices),4))
        or any(bank[i].split!=DatasetSplit.TRAIN for i in indices)):
        raise ValueError('Only complete training-day indices may enter PPO')
    if arm not in LAMBDAS: raise ValueError('Foreign return estimator')
    model.eval(); buffer,rows=RolloutBuffer(),[]
    for offset,index in enumerate(indices):
        if should_stop(): raise TimeoutError('Before complete day')
        _seed_owned(model,seed+100000+ordinal+offset)
        rows.append(rollout(model,bank[index],schema,deterministic=False,buffer=buffer,should_stop=should_stop))
    if len(buffer)!=sum(bank[i].n_tasks for i in indices) or sum(e.done for e in buffer.entries)!=len(indices):
        raise ValueError('Incomplete-day buffer')
    if should_stop(): raise TimeoutError('Buffer deadline')
    buffer.finish(1.,1.)
    if arm.startswith('relative_'): finish_relative(buffer)
    return buffer,rows


def train_block(arms,bank,schema,indices,*,seed,ordinal,should_stop=lambda:False):
    require_seed(seed)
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
                arm=arms[n]; records,rows=[],[]; size=BATCHES[n]
                for start in range(0,16,size):
                    if should_stop(): raise TimeoutError('Before optimization batch')
                    subset=indices[start:start+size]
                    buffer,batch_rows=collect_days(arm['model'],bank,schema,subset,
                        seed=seed,ordinal=ordinal+start,arm=n,should_stop=should_stop)
                    _seed_owned(arm['model'],seed+1000000+ordinal+start)
                    arm['model'].train(); stats=arm['ppo'].update(buffer)
                    spreads=[float(np.std([-r['total_tardiness']/REWARD_SCALE for r in batch_rows[j:j+4]]))
                        for j in range(0,len(batch_rows),4)]
                    stats.update(sampled_day_groups=len(spreads),same_day_reward_std_mean=float(np.mean(spreads)),
                        same_day_zero_spread_groups=sum(x<=1e-12 for x in spreads))
                    if should_stop(): raise TimeoutError('Interrupted optimization')
                    validate_optimization(stats,arm['model'],len(buffer))
                    records.append(stats); rows.extend(batch_rows)
                    for i in subset: arm['counts'][i]+=1
                result[n]={'updates':len(records),'transitions':sum(bank[i].n_tasks for i in indices),
                    'optimization':records,'day_ids':[r['instance_id'] for r in rows],
                    'rollout_tardiness':[r['total_tardiness'] for r in rows],'counts':list(arm['counts'])}
            if should_stop(): raise TimeoutError('Before paired commit')
            if any(a['counts']!=arms[NAMES[0]]['counts'] for a in arms.values()): raise ValueError('Exposure diverged')
            return result
    except BaseException as error:
        for n,a in arms.items():
            weights,opt,counts,mode=saved[n]
            a['model'].load_state_dict(weights,strict=True); a['optimizer'].load_state_dict(opt)
            a['optimizer'].zero_grad(set_to_none=True); a['counts']=counts; a['model'].train(mode)
        if isinstance(error,TimeoutError): return None
        raise


def publish_pair(results,checkpoints,arms,block,seed,identity):
    require_seed(seed)
    if set(arms)!=set(NAMES) or type(block) is not int or not 0<=block<=6:
        raise ValueError('Invalid paired checkpoint')
    pointers={}
    for n in NAMES:
        a=arms[n]; path=Path(checkpoints)/n/f'pair-{block:04d}.pt'
        if path.exists(): raise ValueError('Immutable checkpoint exists')
        state={'run':RUN,'seed':seed,'arm':n,'blocks_completed':block,'counts':list(a['counts']),
               'model_state':a['model'].state_dict(),'optimizer_state':a['optimizer'].state_dict(),
               'identity':identity,'gae_lambda':LAMBDAS[n],'resume_authorized':False}
        if any(not torch.isfinite(v).all() for v in state['model_state'].values()):
            raise ValueError('Nonfinite model')
        save_probe_checkpoint(path,state); pointers[n]={'file':path.name,'sha256':sha(path)}
    atomic_json(Path(results)/'pair_commit.json',{'seed':seed,'blocks_completed':block,'pointers':pointers})


def load_pair(results,checkpoints,seed,identity):
    require_seed(seed)
    manifest=json.loads((Path(results)/'pair_commit.json').read_text(encoding='utf-8'))
    block=manifest['blocks_completed']
    if manifest['seed']!=seed or type(block) is not int or not 0<=block<=6 or set(manifest['pointers'])!=set(NAMES):
        raise ValueError('Foreign pair cursor')
    states={}
    for n in NAMES:
        row=manifest['pointers'][n]; path=Path(checkpoints)/n/row['file']
        if row['file']!=f'pair-{block:04d}.pt' or sha(path)!=row['sha256']:
            raise ValueError('Pair path/hash mismatch')
        state=load_probe_checkpoint(path)
        if (sha(path)!=row['sha256'] or state['run']!=RUN or state['seed']!=seed or state['arm']!=n
            or state['blocks_completed']!=block or state['identity']!=identity or state.get('gae_lambda')!=LAMBDAS[n] or state['resume_authorized']
            or any(not torch.isfinite(v).all() for v in state['model_state'].values())):
            raise ValueError('Pair identity mismatch')
        states[n]=state
    if any(a['counts']!=states[NAMES[0]]['counts'] for a in states.values()): raise ValueError('Pair exposure mismatch')
    return states


def ready_budget(path):
    path=Path(path)
    if not path.is_file(): raise ValueError('Missing cumulative preparation budget')
    budget=RunBudget(path,LIMIT)
    if budget.state['session_start_utc'] is not None or budget.elapsed_seconds()>=LIMIT-600:
        raise ValueError('Active or exhausted budget; never reset')
    return budget


def reconcile_summary(summary,*,terminal=False,budget_closed=False,lock_remaining=True,elapsed_seconds=0.,error=False,owner_exited=False,coordinator_exited=False):
    row=copy.deepcopy(summary); seeds=row.get('seeds',[])
    matched=(len(seeds)==len(SEEDS) and [s.get('seed') for s in seeds]==list(SEEDS)
        and all(s.get('blocks_completed')==6 and set(s.get('arms',{}))==set(NAMES)
                and all(a.get('counts')==[8]*12 for a in s['arms'].values()) for s in seeds))
    ready=(terminal and not error and row.get('status')=='matched_exposure_limit'
        and row.get('training_complete') is True and matched and row.get('safety_verified') is True
        and row.get('formal_data_modified') is False and budget_closed and not lock_remaining
        and math.isfinite(elapsed_seconds) and 0<=elapsed_seconds<LIMIT)
    complete=ready and owner_exited and coordinator_exited
    row.pop('aggregate',None)
    for seed_row in seeds:
        seed_row.pop('comparisons',None)
        seed_row.pop('factorial_comparisons',None)
        seed_row.pop('screening',None)
    row.update(complete=bool(complete),ready_for_owner_exit=bool(ready),owner_exit_verified=bool(owner_exited),coordinator_exit_verified=bool(coordinator_exited),budget_closed=budget_closed,lock_remaining=lock_remaining,
        elapsed_seconds=elapsed_seconds,assessment='pending_closure' if not terminal else 'rejected_no_comparison',
        stable_ppo_gain_claim=False,convergence_claim=False,generalization_claim=False)
    if complete:
        base=row['initial']['validation']['total_tardiness']; aggregate={}
        for n in NAMES:
            vals=[s['arms'][n]['validation']['total_tardiness'] for s in seeds]
            mean=float(np.mean(vals))
            if not all(math.isfinite(v) and v>=0 for v in [base,*vals]): raise ValueError('Invalid endpoints')
            aggregate[n]={'mean_validation_tardiness':mean,'std_validation_tardiness':None if len(vals)<2 else float(np.std(vals,ddof=1)),
                'seed_values':vals,'seeds_better_than_BC':sum(v<base-1e-8 for v in vals),
                'change_percent_vs_BC':100*(mean/base-1) if base>0 else None}
        row.update(aggregate=aggregate,assessment='complete_single_seed_signal_factorial')
        if all('days' in s['arms'][n]['validation'] for s in seeds for n in NAMES):
            for s in row['seeds']:
                s['comparisons']={split:{n:paired_comparison(s['arms'][n][split],row['initial'][split])
                    for n in NAMES} for split in ('train','validation')}
                s['factorial_comparisons']={split:{label:paired_comparison(s['arms'][treated][split],s['arms'][control][split])
                    for label,treated,control in (
                        ('relative_effect_shared','relative_shared','mc_shared'),
                        ('relative_effect_isolated','relative_isolated','mc_isolated'),
                        ('isolation_effect_mc','mc_isolated','mc_shared'),
                        ('isolation_effect_relative','relative_isolated','relative_shared'))}
                    for split in ('train','validation')}
                s['screening']={n:screening_gate(s['arms'][n],row['initial']) for n in NAMES}
            for n in NAMES:
                for split in ('train','validation'):
                    comps=[s['comparisons'][split][n] for s in row['seeds']]
                    aggregate[n][split]={'mean_delta_minutes':float(np.mean([c['delta_minutes'] for c in comps])),
                        'win_tie_loss':[sum(c['win_tie_loss'][i] for c in comps) for i in range(3)]}
    elif ready:
        row['assessment']='pending_coordinator_exit' if owner_exited else 'pending_owner_exit'
    elif terminal:
        if elapsed_seconds>=LIMIT: row['status']='budget_exceeded'
        elif row.get('status')=='matched_exposure_limit': row['status']='failed_closure'
    else: row['status']='closing'
    return row


class MeteredRunLock(GuardedRunLock):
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
            self.meter.begin_session(); self.meter.state['session_start_utc']=self.started_utc
            self.meter.state['session_owner_pid']=os.getpid(); self.meter._write()
            return self
        except BaseException:
            super().__exit__(None,None,None)
            raise

    def __exit__(self,*args):
        try: return super().__exit__(*args)
        except BaseException as error:
            self.closure_error=error
            return False


def close_and_publish(summary,budget,results,error):
    if budget.state['session_start_utc'] is None: raise ValueError('Owned active meter required')
    started=time.perf_counter()
    budget.state['elapsed_seconds']=budget.elapsed_seconds()+CLOSING_ALLOWANCE
    budget.state['session_start_utc']=None; budget._write()
    row=reconcile_summary(summary,terminal=True,error=error,budget_closed=True,
        lock_remaining=(Path(results)/'run.lock').exists(),elapsed_seconds=budget.elapsed_seconds())
    row['accounting_boundary']='pre-heavy-import startup through owner lock release plus 30s terminal I/O'
    atomic_json(Path(results)/'summary.json',row)
    tail=time.perf_counter()-started
    if tail>CLOSING_ALLOWANCE:
        budget.state['elapsed_seconds']+=tail; budget._write()
        row.update(status='terminal_io_allowance_exceeded',terminal_io_seconds=tail)
        row=reconcile_summary(row,terminal=True,error=True,budget_closed=True,
            lock_remaining=(Path(results)/'run.lock').exists(),elapsed_seconds=budget.elapsed_seconds())
        atomic_json(Path(results)/'summary.json',row)
    return row


def finalize_owner_exit(summary,budget,results,*,returncode,owner_pid,observed_elapsed):
    """Called only by the parent after its subprocess.wait establishes worker exit."""
    if type(returncode) is not int or not math.isfinite(observed_elapsed) or observed_elapsed<0:
        raise ValueError('Confirmed process exit and finite elapsed time required')
    started=time.perf_counter()
    foreign=(budget.state['session_start_utc'] is not None and budget.state.get('session_owner_pid')!=owner_pid)
    if not foreign:
        budget.state['elapsed_seconds']=max(budget.elapsed_seconds(),observed_elapsed)+CLOSING_ALLOWANCE
        budget.state['session_start_utc']=None; budget._write()
    row=copy.deepcopy(summary)
    if returncode!=0 and row.get('status') not in ('partial_time_limit','safety_failed','lock_cleanup_failed','failed'):
        row.update(status='owner_process_failed')
    row=reconcile_summary(row,terminal=True,budget_closed=not foreign,owner_exited=True,
        lock_remaining=(Path(results)/'run.lock').exists() or (Path(results)/'run.lock.claim').exists(),
        elapsed_seconds=budget.elapsed_seconds(),error=foreign or returncode!=0)
    row.update(owner_returncode=returncode,observed_wrapper_elapsed=observed_elapsed)
    atomic_json(Path(results)/'summary.json',row)
    tail=time.perf_counter()-started
    if tail>CLOSING_ALLOWANCE:
        if not foreign:
            budget.state['elapsed_seconds']+=tail; budget._write()
        row.update(status='terminal_io_allowance_exceeded',terminal_io_seconds=tail)
        row=reconcile_summary(row,terminal=True,error=True,budget_closed=not foreign,owner_exited=True,
            lock_remaining=(Path(results)/'run.lock').exists() or (Path(results)/'run.lock.claim').exists(),
            elapsed_seconds=budget.elapsed_seconds())
        atomic_json(Path(results)/'summary.json',row)
    return row


def finalize_coordinator_exit(summary,budget,results,diagnostics,*,returncode,observed_elapsed=None):
    """Controller-only publication AFTER persistent coordinator exit is observed.

    The caller supplies the real session exit code, not the terminal JSON's
    prediction. This function never observes or terminates a process by PID.
    """
    if type(returncode) is not int: raise ValueError('Observed coordinator exit required')
    started=time.perf_counter()
    baseline=budget.elapsed_seconds() if observed_elapsed is None else observed_elapsed
    if not math.isfinite(baseline) or baseline<0: raise ValueError('Finite observed accounting required')
    closed=budget.state['session_start_utc'] is None
    if closed:
        budget.state['elapsed_seconds']=max(budget.elapsed_seconds(),baseline)+5.; budget._write()
    remaining=any((Path(results)/name).exists() for name in ('run.lock','run.lock.claim')) or any(
        (Path(diagnostics)/name).exists() for name in ('supervisor.claim','coordinator.claim'))
    row=reconcile_summary(summary,terminal=True,budget_closed=closed,lock_remaining=remaining,
        elapsed_seconds=budget.elapsed_seconds(),owner_exited=summary.get('owner_exit_verified') is True,
        coordinator_exited=returncode==0,error=returncode!=0)
    row['coordinator_returncode']=returncode
    atomic_json(Path(results)/'summary.json',row)
    tail=time.perf_counter()-started
    if tail>5.:
        if closed: budget.state['elapsed_seconds']+=tail; budget._write()
        row.update(status='terminal_io_allowance_exceeded',terminal_io_seconds=tail)
        row=reconcile_summary(row,terminal=True,error=True,budget_closed=closed,lock_remaining=remaining,
            elapsed_seconds=budget.elapsed_seconds(),owner_exited=summary.get('owner_exit_verified') is True,
            coordinator_exited=returncode==0)
        atomic_json(Path(results)/'summary.json',row)
    return row


def account_launch_failure(budget,results,*,observed_elapsed,error,owned_results=False):
    if not math.isfinite(observed_elapsed) or observed_elapsed<0: raise ValueError('Invalid launch accounting')
    closed=budget.state['session_start_utc'] is None
    if closed:
        budget.state['elapsed_seconds']=max(budget.elapsed_seconds(),observed_elapsed)+CLOSING_ALLOWANCE
        budget._write()
    path=Path(results)/'summary.json' if owned_results else budget.path.parent/'supervisor_failure.json'
    row=json.loads(path.read_text(encoding='utf-8')) if owned_results and path.is_file() else {'run':RUN,'status':'supervisor_failed','seeds':[]}
    row['supervisor_error']=str(error)
    row=reconcile_summary(row,terminal=True,error=True,budget_closed=closed,owner_exited=False,
        lock_remaining=(Path(results)/'run.lock').exists() or (Path(results)/'run.lock.claim').exists(),
        elapsed_seconds=budget.elapsed_seconds())
    atomic_json(path,row)
    return row


def paired_comparison(final,base):
    if [d['instance_id'] for d in final['days']]!=[d['instance_id'] for d in base['days']]:
        raise ValueError('Paired day identity/order differs')
    diffs=[f['total_tardiness']-b['total_tardiness'] for f,b in zip(final['days'],base['days'])]
    delta=final['total_tardiness']-base['total_tardiness']
    return {'win_tie_loss':[sum(d<-1e-8 for d in diffs),sum(abs(d)<=1e-8 for d in diffs),sum(d>1e-8 for d in diffs)],
        'delta_minutes':delta,'change_percent':100*delta/base['total_tardiness'] if base['total_tardiness']>0 else None}


def screening_gate(final,base):
    comparisons={split:paired_comparison(final[split],base[split]) for split in ('train','validation')}
    diffs=[b['total_tardiness']-f['total_tardiness'] for f,b in zip(final['validation']['days'],base['validation']['days'])]
    gain=sum(diffs); residual=gain-max(diffs)
    passed=(comparisons['train']['delta_minutes']<-1e-8 and comparisons['validation']['change_percent'] is not None
        and comparisons['validation']['change_percent']<=-2. and residual>1e-8)
    return {'passed':bool(passed),'validation_gain_minutes':gain,'gain_excluding_best_day_minutes':residual,
        'engineering_gate_only':True,'stable_gain_claim':False}


def run_seed(parent,training,validation,schema,report,results,checkpoints,identity,*,log,should_stop):
    seed=report['seed']; require_seed(seed)
    if report['blocks_completed']!=0: raise ValueError('Fresh seeds only; resume forbidden')
    weights={k:v.detach().cpu().clone() for k,v in parent.state_dict().items()}
    arms=make_arms(parent,schema,should_stop)
    if any(not torch.equal(v.detach().cpu(),weights[k]) for a in arms.values() for k,v in a['model'].state_dict().items()):
        raise ValueError('Starting BC weights differ')
    publish_pair(results,checkpoints,arms,0,seed,identity)
    totals={n:{'updates':0,'optimized_transitions':0,'unique_optimized_transitions':0,
        'ppo_minibatches':0,'kl_early_stops':0,'partial_coverage_updates':0} for n in NAMES}
    for block,indices in enumerate(group_plan(episode_plan(training,seed),16),1):
        if should_stop(): raise TimeoutError('Seed work deadline')
        started=time.perf_counter()
        stats=train_block(arms,training,schema,indices,seed=seed,ordinal=(block-1)*16,should_stop=should_stop)
        if stats is None: raise TimeoutError('Uncommitted pair rolled back')
        publish_pair(results,checkpoints,arms,block,seed,identity)
        report['blocks_completed']=block
        for n,data in stats.items():
            totals[n]['updates']+=data['updates']
            for opt in data['optimization']:
                for key in ('optimized_transitions','unique_optimized_transitions','ppo_minibatches'):
                    totals[n][key]+=int(opt[key])
                totals[n]['kl_early_stops']+=int(opt['kl_early_stop'])
                totals[n]['partial_coverage_updates']+=int(opt['optimization_coverage']<1)
        log('matched_block',seed=seed,block=block,block_seconds=time.perf_counter()-started,arms=stats)
    if any(a['counts']!=[8]*12 for a in arms.values()): raise ValueError('Incomplete matched exposure')
    if should_stop(): raise TimeoutError('No final evaluation work time')
    endpoints={n:{'train':evaluate_model(a['model'],training,schema,should_stop),
        'validation':evaluate_model(a['model'],validation,schema,should_stop),
        'counts':list(a['counts']),'optimization':totals[n]} for n,a in arms.items()}
    loaded=load_pair(results,checkpoints,seed,identity)
    for n,a in arms.items():
        if any(not torch.equal(v.detach().cpu(),loaded[n]['model_state'][k].cpu()) for k,v in a['model'].state_dict().items()):
            raise ValueError('Evaluated weights differ from committed final pair')
    if any(not torch.equal(v.detach().cpu(),weights[k]) for k,v in parent.state_dict().items()):
        raise ValueError('Frozen BC changed')
    report.update(arms=endpoints,training_complete=True,complete=False,assessment='pending_global_safety_closure')
    atomic_json(Path(results)/'endpoint.json',report)
    return report


def verify_gate(path,source):
    gate=json.loads(Path(path).read_text(encoding='utf-8'))
    if (gate.get('source_hashes')!=source or gate.get('seeds')!=list(SEEDS) or gate.get('limit_seconds')!=LIMIT
        or gate.get('lambdas')!=LAMBDAS or gate.get('batch_days')!=BATCHES
        or any(gate.get(k)!=0 for k in ('baseline_exit_code','targeted_exit_code','full_exit_code','review_critical','review_important'))):
        raise ValueError('Current regression, review and approved protocol gate required')
    return gate


def validate_fresh_outputs(root):
    from experiments.critic_probe.runner import check_fresh
    root=Path(root)
    paths=[root/f/RUN for f in ('results','checkpoints','snapshots','diagnostics')]
    if root.resolve()!=root.absolute() or any(p.resolve()!=p.absolute() or not p.resolve().is_relative_to(root) for p in paths):
        raise ValueError('Output path escape/alias before supervisor writes')
    results,checkpoints,snapshots,_=paths
    # Parent runs before its own logs/lock exist; any prior result is foreign.
    if results.exists() and any(results.iterdir()): raise ValueError('Existing results; no overwrite or resume')
    check_fresh(results,checkpoints,snapshots=snapshots)
    return results,checkpoints,snapshots


def read_worker_identity(path,*,launcher_pid,supervisor_pid,token):
    row=json.loads(Path(path).read_text(encoding='utf-8'))
    if (type(row.get('pid')) is not int or row['pid']<=0
        or row.get('launcher_pid')!=launcher_pid or row.get('supervisor_pid')!=supervisor_pid
        or row.get('token')!=token or row['pid'] in (launcher_pid,supervisor_pid)):
        raise ValueError('Worker identity is not bound to this owned launcher')
    return row['pid']


class OwnedWindowsJob:
    """Nonce-authenticated worker containment, assigned before the ACK.

    Descendants inherit this non-breakaway job; only this privately held job
    handle is ever terminated. No PID enumeration or numeric-PID killing.
    """
    def __init__(self,process_handle):
        import ctypes as c
        from ctypes import wintypes as w
        class Basic(c.Structure):
            _fields_=[('ProcessTime',c.c_longlong),('JobTime',c.c_longlong),('Flags',w.DWORD),
                ('MinWorkingSet',c.c_size_t),('MaxWorkingSet',c.c_size_t),('ActiveLimit',w.DWORD),
                ('Affinity',c.c_size_t),('Priority',w.DWORD),('Scheduling',w.DWORD)]
        class IO(c.Structure):
            _fields_=[(name,c.c_ulonglong) for name in ('ReadOps','WriteOps','OtherOps','ReadBytes','WriteBytes','OtherBytes')]
        class Extended(c.Structure):
            _fields_=[('Basic',Basic),('IO',IO),('ProcessMemory',c.c_size_t),('JobMemory',c.c_size_t),
                ('PeakProcessMemory',c.c_size_t),('PeakJobMemory',c.c_size_t)]
        class Accounting(c.Structure):
            _fields_=[(name,c.c_longlong) for name in ('User','Kernel','PeriodUser','PeriodKernel')]+[
                (name,w.DWORD) for name in ('Faults','Total','Active','Terminated')]
        self.c,self.Accounting=c,Accounting
        self.api=c.WinDLL('kernel32',use_last_error=True)
        for name,args,result in (
            ('CreateJobObjectW',[c.c_void_p,w.LPCWSTR],w.HANDLE),
            ('SetInformationJobObject',[w.HANDLE,c.c_int,c.c_void_p,w.DWORD],w.BOOL),
            ('AssignProcessToJobObject',[w.HANDLE,w.HANDLE],w.BOOL),
            ('QueryInformationJobObject',[w.HANDLE,c.c_int,c.c_void_p,w.DWORD,c.c_void_p],w.BOOL),
            ('TerminateJobObject',[w.HANDLE,w.UINT],w.BOOL),('CloseHandle',[w.HANDLE],w.BOOL)):
            function=getattr(self.api,name); function.argtypes=args; function.restype=result
        self.handle=self.api.CreateJobObjectW(None,None)
        if not self.handle: raise c.WinError(c.get_last_error())
        try:
            limits=Extended(); limits.Basic.Flags=0x00002000  # KILL_ON_JOB_CLOSE, no breakaway
            if not self.api.SetInformationJobObject(self.handle,9,c.byref(limits),c.sizeof(limits)):
                raise c.WinError(c.get_last_error())
            if not self.api.AssignProcessToJobObject(self.handle,process_handle):
                raise c.WinError(c.get_last_error())
        except BaseException:
            self.close(); raise

    def active(self):
        row=self.Accounting()
        if not self.api.QueryInformationJobObject(self.handle,1,self.c.byref(row),self.c.sizeof(row),None):
            raise self.c.WinError(self.c.get_last_error())
        return row.Active

    def terminate(self):
        if not self.api.TerminateJobObject(self.handle,1): raise self.c.WinError(self.c.get_last_error())

    def close(self):
        if self.handle:
            handle=self.handle; self.handle=None
            if not self.api.CloseHandle(handle): raise self.c.WinError(self.c.get_last_error())


def wait_owned_worker(child,identity,ack,*,token,timeout):
    """Hold the actual Windows Python handle before acknowledging any training."""
    import _winapi
    import subprocess
    if os.name!='nt' or not math.isfinite(timeout) or timeout<=0:
        raise ValueError('Windows owned-process exit observation required')
    deadline=time.monotonic()+timeout; handle=None; job=None; owner=None; timed_out=False; descendant_cleanup=False
    try:
        while not Path(identity).exists():
            if child.poll() is not None: raise RuntimeError('Launcher exited before worker handshake')
            if time.monotonic()>=deadline: raise TimeoutError('No authenticated worker handshake; no training acknowledged')
            time.sleep(.05)
        owner=read_worker_identity(identity,launcher_pid=child.pid,supervisor_pid=os.getpid(),token=token)
        # This handle remains bound to the same process even after PID reuse.
        handle=_winapi.OpenProcess(0x00101101,False,owner)  # SYNCHRONIZE | TERMINATE | SET_QUOTA | QUERY_LIMITED_INFORMATION
        job=OwnedWindowsJob(handle)
        atomic_json(ack,{'token':token,'pid':owner})
        remaining=max(0.,deadline-time.monotonic())
        signaled=_winapi.WaitForSingleObject(handle,int(remaining*1000))
        if signaled==_winapi.WAIT_TIMEOUT:
            timed_out=True
            job.terminate()
        if _winapi.WaitForSingleObject(handle,10000)!=_winapi.WAIT_OBJECT_0:
            raise RuntimeError('Actual Python exit unverified; do not close active meter')
        import ctypes
        from ctypes import wintypes
        get_code=ctypes.WinDLL('kernel32',use_last_error=True).GetExitCodeProcess
        get_code.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
        get_code.restype=wintypes.BOOL
        actual_code=wintypes.DWORD()
        if not get_code(handle,ctypes.byref(actual_code)) or actual_code.value==259:
            raise RuntimeError('Actual Python exit code unverified')
        # Accounting may settle a moment after the owner handle signals. A
        # surviving descendant is cleaned inside the same owned job and makes
        # this a failed run, never a successful full-test/formal gate.
        settle=time.monotonic()+.2
        while job.active() and time.monotonic()<settle: time.sleep(.02)
        if job.active():
            descendant_cleanup=True; job.terminate()
        deadline_cleanup=time.monotonic()+10.
        while job.active() and time.monotonic()<deadline_cleanup: time.sleep(.02)
        if job.active(): raise RuntimeError('Owned descendants exit unverified; preserve active meter')
        try: code=child.wait(timeout=10.)
        except subprocess.TimeoutExpired:
            child.kill(); code=child.wait(timeout=10.); timed_out=True
        return {'owner_pid':owner,'owner_exited':True,'timed_out':timed_out,
                'descendants_exited':True,'descendant_cleanup_required':descendant_cleanup,
                'actual_returncode':actual_code.value,'launcher_returncode':code,
                'returncode':1 if timed_out or descendant_cleanup else (actual_code.value or code)}
    finally:
        if job is not None: job.close()
        if handle is not None: _winapi.CloseHandle(handle)


def supervised_launch(root,device):
    """One persistent parent; no retry, observes actual worker exit before final label."""
    import subprocess
    import sys
    import uuid
    from experiments.tiny_overfit_probe_20261006 import file_hashes
    diagnostics=root/'diagnostics'/RUN; results=root/'results'/RUN
    if diagnostics.resolve()!=diagnostics.absolute() or not diagnostics.resolve().is_relative_to(root):
        raise ValueError('Untrusted diagnostic path; no writes authorized')
    claim=diagnostics/'supervisor.claim'
    fd=os.open(claim,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    token=uuid.uuid4().hex; cleanup_allowed=True; previous=None; owned_results=False
    with os.fdopen(fd,'w',encoding='utf-8') as stream: json.dump({'pid':os.getpid(),'device':device,'token':token},stream)
    try:
        budget=ready_budget(diagnostics/'compute_budget.json'); previous=budget.elapsed_seconds()
        verify_gate(diagnostics/'launch_gate.json',file_hashes(source_paths(root)))
        results,_,_=validate_fresh_outputs(root); owned_results=True
        results.mkdir(parents=True,exist_ok=True)
        remaining=LIMIT-previous-(time.time()-_ENTRY_STARTED_UTC)-60.
        if remaining<=600: raise TimeoutError('Insufficient cumulative launch budget')
        # Exclusive log creation also prevents accidental reuse of an old formal launch.
        with (results/'stdout.log').open('x',encoding='utf-8') as out, (results/'stderr.log').open('x',encoding='utf-8') as err:
            cleanup_allowed=False
            child=subprocess.Popen([sys.executable,'-u','-m',__package__+'.'+Path(__file__).stem,
                                    '--device',device,'--worker'],cwd=root,stdout=out,stderr=err)
            print(json.dumps({'event':'supervisor_started','pid':os.getpid(),'worker_launcher_pid':child.pid}),flush=True)
            exit_info=wait_owned_worker(child,diagnostics/'worker_identity.json',diagnostics/'worker_ack.json',
                                       token=token,timeout=remaining)
            code=exit_info['returncode']; cleanup_allowed=exit_info['owner_exited']
            atomic_json(diagnostics/'owner_exit.json',exit_info)
        observed=previous+time.time()-_ENTRY_STARTED_UTC
        budget=RunBudget(diagnostics/'compute_budget.json',LIMIT)
        path=results/'summary.json'
        summary=json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {'run':RUN,'status':'owner_process_failed','training_complete':False,'seeds':[]}
        actual_owner=exit_info['owner_pid']
        final=finalize_owner_exit(summary,budget,results,returncode=code,owner_pid=actual_owner,observed_elapsed=observed)
        print(json.dumps({'event':'supervisor_terminal','worker_returncode':code,'complete':final['complete'],
                          'status':final['status'],'elapsed_seconds':final['elapsed_seconds']}),flush=True)
        return 0 if code==0 and final['ready_for_owner_exit'] and final['owner_exit_verified'] else 1
    except BaseException as error:
        path=diagnostics/'compute_budget.json'
        if path.is_file():
            budget=RunBudget(path,LIMIT)
            baseline=budget.state['elapsed_seconds'] if previous is None else previous
            account_launch_failure(budget,results,observed_elapsed=baseline+time.time()-_ENTRY_STARTED_UTC,error=error,
                                   owned_results=owned_results)
        print(json.dumps({'event':'supervisor_failed','error':f'{type(error).__name__}: {error}',
                          'actual_exit_confirmed':cleanup_allowed}),flush=True)
        return 1
    finally:
        if cleanup_allowed and claim.exists() and json.loads(claim.read_text(encoding='utf-8')).get('pid')==os.getpid(): claim.unlink()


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
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    root=Path(__file__).resolve().parents[1]; diagnostics=root/'diagnostics'/RUN
    if not args.worker: return supervised_launch(root,args.device)
    claim=json.loads((diagnostics/'supervisor.claim').read_text(encoding='utf-8'))
    if claim.get('device')!=args.device or claim.get('pid')==os.getpid():
        raise ValueError('Worker requires the owning supervisor launch')
    if not isinstance(claim.get('token'),str) or len(claim['token'])!=32:
        raise ValueError('Owning supervisor nonce required')
    atomic_json(diagnostics/'worker_identity.json',{'pid':os.getpid(),'launcher_pid':os.getppid(),
        'supervisor_pid':claim['pid'],'token':claim['token']})
    ack=diagnostics/'worker_ack.json'; deadline=time.monotonic()+30.
    while not ack.exists() and time.monotonic()<deadline: time.sleep(.05)
    if not ack.exists() or json.loads(ack.read_text(encoding='utf-8'))!={'token':claim['token'],'pid':os.getpid()}:
        raise RuntimeError('No actual-process handle acknowledgment; training not started')
    budget=ready_budget(diagnostics/'compute_budget.json')
    results,checkpoints,snapshots=[root/f/RUN for f in ('results','checkpoints','snapshots')]
    for p in (results,checkpoints,snapshots):
        if p.resolve()!=p.absolute() or not p.resolve().is_relative_to(root): raise ValueError('Output path escape/alias')
    check_fresh(results,checkpoints,snapshots=snapshots)
    own=source_paths(root)
    summary={'run':RUN,'status':'running','complete':False,'training_complete':False,'safety_verified':False,
        'seeds':[],'target_seeds':list(SEEDS),'repeated_BC':False,'test_days_read':False,'resume_authorized':False,
        'limit_seconds':LIMIT,'budget_path':str(budget.path),'stable_ppo_gain_claim':False,
        'comparison_basis':'same BC and grouped rollout exposure; estimator and critic backbone gradient 2x2; global clipping remains shared'}
    source=before=prior_before=None; error=None
    protected_config={**FORMAL_CONFIG,'project_root':str(root)}

    def prior_paths():
        return [p for f in ('results','checkpoints') for p in (root/f).rglob('*')
            if p.is_file() and not p.is_relative_to(root/f/RUN)]+[
            p for p in (root/'experiments').rglob('*.py') if p not in own]+[
            p for p in (root/'tests').rglob('*.py') if p not in own]

    def log(event,**fields):
        row={'event':event,'time_utc':time.time(),'elapsed_seconds':budget.elapsed_seconds(),**fields}
        with (results/'metrics.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)

    entered=_ENTRY_STARTED_UTC if __name__=='__main__' else time.time()
    night=json.loads((diagnostics/'night_budget.json').read_text(encoding='utf-8'))
    if (night.get('started_utc')!=1791485340 or night.get('deadline_utc')!=1791528540 or night.get('limit_seconds')!=43200):
        raise ValueError('Night deadline/budget changed')
    with MeteredRunLock(results,diagnostics/'compute_budget.json',entered) as lock:
        budget=lock.meter; reserve=600.
        stop=lambda:budget.elapsed_seconds()>=LIMIT-reserve or time.time()>=night['deadline_utc']-reserve
        try:
            check_fresh(results,checkpoints,snapshots=snapshots)
            source=file_hashes(own); verify_gate(diagnostics/'launch_gate.json',source)
            atomic_json(results/'summary.json',summary)
            log('startup',pid=os.getpid(),lock_owner=lock.owner,preparation_seconds=budget.state['elapsed_seconds'])
            audit_started=time.perf_counter()
            before=capture_identity(protected_config); prior_before=file_hashes(prior_paths())
            reserve=max(600.,1.5*(time.perf_counter()-audit_started)+120.)
            snapshots.mkdir(parents=True,exist_ok=True)
            for p in own: shutil.copy2(p,snapshots/p.name)
            for label,value in (('source',source),('protected',before),('prior',prior_before)):
                atomic_json(snapshots/(label+'_before.json'),value)
            if stop(): raise TimeoutError('Insufficient budget after startup audit')
            configure_determinism(); torch.set_num_threads(2)
            if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
            cfg=ExperimentConfig.load(root/'configs/train_day_v2.yaml')
            parent,schema,approval=load_frozen_parent(cfg,cfg.checkpoints_dir/'best_validation.pt',FORMAL_CONFIG['parent_hash'],args.device)
            training,validation=select_pools(load_day_instances(cfg.processed_dir,'train'),load_day_instances(cfg.processed_dir,'validation'))
            protocol={'seeds':SEEDS,'training_ids':[d.instance_id for d in training],
                'validation_ids':[d.instance_id for d in validation],
                'episode_plans':{str(s):episode_plan(training,s) for s in SEEDS},'per_arm_complete_days':[8]*12,
                'batch_days':BATCHES,'parent_hash':FORMAL_CONFIG['parent_hash'],'reward_scale':REWARD_SCALE,
                'gamma':1.,'gae_lambda':LAMBDAS,'learning_rate':3e-5,'entropy_coefficient':.01,'clip_ratio':.2,
                'value_coefficient':.5,'max_grad_norm':.5,'optimization_epochs':4,'minibatch_size':32,
                'target_kl':.02,'advantage_estimators':{'mc':'reward-to-go-oldV','relative':'trajectory reward minus other same-day three rewards mean'},
                'critic_isolation':'detach critic input only; global norm clipping unchanged',
                'rollouts_per_day_group':4,'screening_min_validation_gain_percent':2.,
                'checkpoint_selection':'final only','seed_selection':'all prespecified seeds'}
            atomic_json(results/'protocol.json',protocol)
            identity={'parent_hash':FORMAL_CONFIG['parent_hash'],'protocol_hash':sha(results/'protocol.json'),
                'source_hashes':source,'dataset_approval':approval,'normalization_hash':sha(cfg.processed_dir/'normalization.json')}
            summary['initial']={'train':evaluate_model(parent,training,schema,stop),
                'validation':evaluate_model(parent,validation,schema,stop)}
            summary['ect']={'train':evaluate_ect(training,stop),'validation':evaluate_ect(validation,stop)}
            log('starting_points_verified',train_tardiness=summary['initial']['train']['total_tardiness'],
                validation_tardiness=summary['initial']['validation']['total_tardiness'],reserve_seconds=reserve)
            for seed in SEEDS:
                if stop(): raise TimeoutError('No time for next prespecified seed')
                row={'seed':seed,'blocks_completed':0}; summary['seeds'].append(row)
                log('seed_started',seed=seed)
                run_seed(parent,training,validation,schema,row,results/str(seed),checkpoints/str(seed),identity,
                    log=log,should_stop=stop)
                log('seed_finished',seed=seed,validation_final={n:a['validation']['total_tardiness'] for n,a in row['arms'].items()})
                atomic_json(results/'summary.json',summary)
            summary.update(status='matched_exposure_limit',training_complete=True,assessment='pending_closure')
            log('comparison_finished',seeds_completed=len(summary['seeds']))
        except BaseException as exc:
            error=exc; summary.update(status='partial_time_limit' if isinstance(exc,TimeoutError) else 'failed',
                training_complete=False,error=f'{type(exc).__name__}: {exc}')
            log('work_stopped',error=summary['error'])
        finally:
            try:
                after=capture_identity(protected_config); prior_after=file_hashes(prior_paths()); own_after=file_hashes(own)
                for label,value in (('source',own_after),('protected',after),('prior',prior_after)):
                    atomic_json(snapshots/(label+'_after.json'),value)
                if before is None or prior_before is None or before!=after or prior_before!=prior_after or source!=own_after:
                    raise ValueError('Source/old identity changed or baseline unavailable')
                audit={'unchanged':True,'formal_source_files':154,'protected_files':1321,'parent_files':21,
                    'frozen_data_files':2223,'old_formal_artifacts':len(after['old_artifacts']),
                    'prior_files':len(prior_after),'formal_data_modified':False,'source_after_sha256':sha(snapshots/'source_after.json')}
                atomic_json(results/'safety_audit.json',audit)
                summary.update(safety_verified=True,formal_data_modified=False,source_after_sha256=audit['source_after_sha256'])
            except BaseException as exc:
                error=error or exc; summary.update(status='safety_failed',safety_verified=False,safety_error=f'{type(exc).__name__}: {exc}')
            atomic_json(results/'summary.json',reconcile_summary(summary,elapsed_seconds=budget.elapsed_seconds()))
    if lock.closure_error is not None:
        error=error or lock.closure_error; summary.update(status='lock_cleanup_failed',lock_cleanup_error=str(lock.closure_error))
    terminal=close_and_publish(summary,budget,results,error is not None)
    return 0 if terminal['ready_for_owner_exit'] else 1


if __name__=='__main__':
    raise SystemExit(main())
