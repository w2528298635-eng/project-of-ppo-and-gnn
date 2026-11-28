"""Approved targeted-only 10-min preparation / 30-min frozen-BC diagnosis."""
import time
ENTRY_UTC=time.time()
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import json
import math
from pathlib import Path
import torch
from experiments import formal_bc_signal_probe_20261008 as core
from experiments.two_case_probe_20261007 import GuardedRunLock
from experiments.critic_probe.runner import atomic_json, capture_identity, check_fresh
from experiments.critic_probe.trajectory import sha, load_frozen_parent, configure_determinism
from experiments.critic_warmup_probe import FORMAL_CONFIG
from experiments.tiny_overfit_probe_20261006 import file_hashes
from vehicle_task_rl.synthetic.budget import RunBudget

RUN='formal_bc_signal_targeted_20261008'
LIMIT=1800.


def supervisor_elapsed(ledger_elapsed,started,now):
    if not all(math.isfinite(x) for x in (ledger_elapsed,started,now)) or ledger_elapsed<0:
        raise ValueError('Invalid supervisor clock')
    return max(ledger_elapsed,max(0.,now-started))


class SamplingLock(GuardedRunLock):
    """One fresh sampling session, independent of the preparation clock."""
    def __init__(self,results,path,entered):
        super().__init__(results)
        self.budget_path=Path(path);self.entered=entered

    def __enter__(self):
        super().__enter__()
        try:
            meter=RunBudget(self.budget_path,LIMIT)
            if (meter.state['session_start_utc'] is not None or meter.state['sessions']!=0
                    or meter.state['elapsed_seconds']!=0):
                raise ValueError('Sampling ledger is used/foreign; no resume or reset')
            if not math.isfinite(self.entered) or not 0<=time.time()-self.entered<LIMIT-180:
                raise ValueError('Sampling entry deadline expired')
            self.budget=meter;self.budget_started=self.entered
            meter.begin_session()
            meter.state.update(session_start_utc=self.entered,session_owner_pid=os.getpid())
            meter._write()
            return self
        except BaseException:
            super().__exit__(None,None,None)
            raise


def source_paths(root):
    return [root/'experiments/formal_bc_signal_probe_20261008.py',
            root/'tests/day/test_formal_bc_signal_probe.py',
            root/'experiments/formal_bc_signal_staged_20261008.py',
            root/'tests/day/test_formal_bc_signal_staged.py',
            root/'experiments/formal_bc_signal_targeted_20261008.py',
            root/'tests/day/test_formal_bc_signal_targeted.py']


def verify_preparation(diagnostics,source):
    """Require honest inherited full-suite evidence plus current targeted/review gates."""
    d=Path(diagnostics)
    if not (d/'preparation_budget.json').is_file():raise ValueError('Missing preparation ledger')
    meter=RunBudget(d/'preparation_budget.json',600.)
    baseline=json.loads((d/'baseline_gate.json').read_text(encoding='utf-8'))
    targeted=json.loads((d/'targeted_gate.json').read_text(encoding='utf-8'))
    review=json.loads((d/'review_gate.json').read_text(encoding='utf-8'))
    old=baseline.get('source',{})
    if (meter.state['sessions']!=1 or meter.state['session_start_utc'] is not None
            or not 0<=meter.elapsed_seconds()<600.
            or baseline.get('exit_code')!=0 or baseline.get('passed')!=475
            or baseline.get('full_current_run') is not False
            or baseline.get('user_approved_targeted_only') is not True
            or len(old)!=2 or any(source.get(k)!=v for k,v in old.items())
            or targeted.get('exit_code')!=0 or targeted.get('source')!=source
            or targeted.get('source_unchanged') is not True
            or review.get('critical')!=0 or review.get('important')!=0 or review.get('source')!=source):
        raise ValueError('Failed, active, over-budget, stale or misrepresented preparation gate')
    evidence=baseline.get('evidence',[])
    if len(evidence)!=2 or any(not Path(x['path']).is_file() or sha(Path(x['path']))!=x['sha256'] for x in evidence):
        raise ValueError('Missing or changed historical full-suite evidence')
    historic=json.loads(Path(evidence[0]['path']).read_text(encoding='utf-8'))
    log=Path(evidence[1]['path']).read_text(encoding='utf-8')
    if (historic.get('exit_code')!=0 or historic.get('source')!=old
            or historic.get('source_unchanged') is not True
            or '475 passed, 1 skipped, 14 warnings in 948.01s' not in log):
        raise ValueError('Historical evidence does not support the inherited baseline')
    return {'full_current_run':False,'baseline_passed':475,'current_verification':'targeted tests plus independent static review'}



def reconcile(row,*,elapsed,budget_closed,locks_clear,owner_exited):
    result=dict(row)
    ready=(row.get('states_completed')==row.get('target_states')==9
        and row.get('safety_verified') is True and row.get('weights_unchanged') is True
        and row.get('status') in ('pending_owner_exit','complete')
        and math.isfinite(elapsed) and 0<=elapsed<LIMIT and budget_closed and locks_clear)
    result.update(complete=bool(ready and owner_exited),owner_exit_verified=bool(owner_exited),
                  elapsed_seconds=elapsed,budget_closed=budget_closed,locks_clear=locks_clear,
                  ppo_gain_claim=False,convergence_claim=False,generalization_claim=False)
    if result['complete']:result['status']='complete'
    elif not math.isfinite(elapsed) or elapsed>=LIMIT:result['status']='budget_exceeded'
    return result


def main(argv=None):
    import argparse
    from vehicle_task_rl.config import ExperimentConfig
    from vehicle_task_rl.synthetic.day_audit import load_day_instances
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args=parser.parse_args(argv)
    root=Path(__file__).absolute().parents[1]
    d=root/'diagnostics'/RUN;r=root/'results'/RUN;s=root/'snapshots'/RUN
    for path in (root,d,r,s):
        if path.resolve()!=path.absolute() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('Output alias/escape refused before writing')
    own=source_paths(root);source=file_hashes(own);basis=verify_preparation(d,source)
    check_fresh(r,root/'checkpoints'/RUN,snapshots=s)
    row={'run':RUN,'status':'running','states_completed':0,'target_states':9,'complete':False,
         'safety_verified':False,'weights_unchanged':False,'owner_exit_verified':False,
         'formal_data_modified':False,'training_updates':0,'device':args.device,'state_files':[],
         'samples_per_action':core.SAMPLES,'seed':core.SEED,'sampling_limit_seconds':LIMIT,
         'preparation_limit_seconds':600,'verification_basis':basis,'interpretation':'TRAIN-only frozen BC action-signal samples; no PPO gain claim'}
    protected={**FORMAL_CONFIG,'project_root':str(root)}
    def prior_paths():
        return [p for folder in ('results','checkpoints') for p in (root/folder).rglob('*')
                if p.is_file() and not p.is_relative_to(root/folder/RUN)]+[
                p for folder in ('experiments','tests') for p in (root/folder).rglob('*.py') if p not in own]+[
                p for p in (root/'diagnostics').glob('*/*') if p.is_file() and p.parent.name!=RUN]
    before=prior_before=model=weights=None;reserve=180.;error=None
    with SamplingLock(r,d/'sampling_budget.json',ENTRY_UTC) as lock:
        budget=lock.budget
        def stop():return budget.elapsed_seconds()>=LIMIT-reserve
        def log(event,**fields):
            item={'event':event,'time_utc':time.time(),'elapsed_seconds':budget.elapsed_seconds(),**fields}
            with (r/'metrics.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
            print(json.dumps(item,ensure_ascii=False,allow_nan=False),flush=True)
        row.update(pid=os.getpid(),lock_owner=lock.owner)
        try:
            atomic_json(r/'summary.json',row);log('startup',source=source)
            if stop():raise TimeoutError('Insufficient sampling budget before audit')
            t=time.perf_counter();before=capture_identity(protected);prior_before=file_hashes(prior_paths())
            reserve=max(180.,1.5*(time.perf_counter()-t)+60.)
            for label,value in (('source',source),('protected',before),('prior',prior_before)):
                atomic_json(s/(label+'_before.json'),value)
            if stop():raise TimeoutError('Insufficient sampling budget after audit')
            configure_determinism();torch.set_num_threads(2)
            if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
            cfg=ExperimentConfig.load(root/'configs/train_day_v2.yaml')
            model,schema,approval=load_frozen_parent(cfg,cfg.checkpoints_dir/'best_validation.pt',FORMAL_CONFIG['parent_hash'],args.device)
            for p in model.parameters():p.requires_grad_(False);p.grad=None
            weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            days=core.select_days(load_day_instances(cfg.processed_dir,'train'))
            atomic_json(r/'protocol.json',{'parent_sha256':FORMAL_CONFIG['parent_hash'],
                'training_ids':[x.instance_id for x in days],
                'state_completed_steps':{x.instance_id:[0,x.n_tasks//2,int(.9*x.n_tasks)] for x in days},
                'samples_per_action':core.SAMPLES,'seed':core.SEED,'gamma':1.,'gae_lambda':.95,
                'candidate_roles':['greedy','second_probability','ect','least_probability'],
                'validation_used':False,'test_used':False,'optimizer_used':False,
                'day_horizon_min':720,'certificate_protected':True,'data_approval':approval,'source':source})
            log('inputs_verified',training_ids=[x.instance_id for x in days],reserve_seconds=reserve)
            for index,day in enumerate(days):
                trace=core.greedy_states(model,day,schema,should_stop=stop);atomic_json(r/f'trace-{index}.json',trace)
                for state in trace['states']:
                    diagnostic=core.diagnose_state(model,day,schema,tuple(map(tuple,state['prefix'])),
                        samples=core.SAMPLES,seed=core.SEED+index*100000+state['completed_steps']*1000,should_stop=stop)
                    if any(not torch.equal(v.detach().cpu(),weights[k]) for k,v in model.state_dict().items()):
                        raise ValueError('Frozen model changed')
                    if any(p.grad is not None for p in model.parameters()):raise ValueError('Unexpected gradient')
                    filename=f"state-{row['states_completed']}.json";atomic_json(r/filename,diagnostic)
                    row['state_files'].append({'file':filename,'sha256':sha(r/filename),'instance_id':day.instance_id,'completed_steps':state['completed_steps']})
                    row['states_completed']+=1;atomic_json(r/'summary.json',row)
                    log('state_finished',states_completed=row['states_completed'],instance_id=day.instance_id,
                        completed_steps=state['completed_steps'],candidate_count=len(diagnostic['candidates']))
            row['status']='pending_owner_exit'
        except BaseException as exc:
            error=exc;row.update(status='partial_time_limit' if isinstance(exc,TimeoutError) else 'failed',error=f'{type(exc).__name__}: {exc}')
            log('work_stopped',error=row['error'])
        finally:
            try:
                after=capture_identity(protected);prior_after=file_hashes(prior_paths());own_after=file_hashes(own)
                for label,value in (('source',own_after),('protected',after),('prior',prior_after)):
                    atomic_json(s/(label+'_after.json'),value)
                if before is None or prior_before is None or before!=after or prior_before!=prior_after or source!=own_after:
                    raise ValueError('Before/after identity differs or unavailable')
                unchanged=model is not None and weights is not None and all(
                    torch.equal(v.detach().cpu(),weights[k]) and torch.isfinite(v).all()
                    for k,v in model.state_dict().items()) and all(p.grad is None for p in model.parameters())
                if not unchanged:raise ValueError('Frozen finite model verification failed')
                audit={'unchanged':True,'formal_source_files':154,'protected_files':1321,'parent_files':21,
                       'frozen_data_files':2223,'old_formal_artifacts':len(after['old_artifacts']),
                       'prior_files':len(prior_after),'weights_unchanged':True,
                       'source_after_sha256':sha(s/'source_after.json'),'formal_data_modified':False}
                atomic_json(r/'safety_audit.json',audit)
                row.update(safety_verified=True,weights_unchanged=True,source_after_sha256=audit['source_after_sha256'])
            except BaseException as exc:
                error=error or exc;row.update(status='safety_failed',safety_verified=False,safety_error=f'{type(exc).__name__}: {exc}')
            atomic_json(r/'summary.json',row)
    budget.state['elapsed_seconds']=max(budget.elapsed_seconds(),time.time()-ENTRY_UTC)+10.;budget._write()
    row=reconcile(row,elapsed=budget.elapsed_seconds(),budget_closed=budget.state['session_start_utc'] is None,
                  locks_clear=not (r/'run.lock').exists() and not (r/'run.lock.claim').exists(),owner_exited=False)
    atomic_json(r/'summary.json',row)
    return 0 if error is None and row['status']=='pending_owner_exit' and not budget.expired() else 1


if __name__=='__main__':raise SystemExit(main())
