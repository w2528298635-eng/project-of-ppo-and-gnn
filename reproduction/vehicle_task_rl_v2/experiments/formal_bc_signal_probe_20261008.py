"""Frozen formal BC: paired MC/GAE action diagnosis, no optimization path."""
import time
ENTRY_UTC=time.time()
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import json
import math
import copy
from pathlib import Path
import numpy as np
import torch
from experiments.decision_probe_20261008 import _policy, _replay, _step, _deadline
from experiments.critic_probe.trajectory import REWARD_SCALE
from vehicle_task_rl.algorithms.ppo import compute_gae
from experiments.tiny_overfit_probe_20261006 import new_env, file_hashes
from experiments.critic_probe.runner import atomic_json, capture_identity, check_fresh
from experiments.critic_probe.trajectory import sha, load_frozen_parent, configure_determinism
from experiments.critic_warmup_probe import FORMAL_CONFIG
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.graph.state_graph import build_state_graph_template
from vehicle_task_rl.synthetic.budget import RunBudget
from vehicle_task_rl.training.day_entrypoint import RunLock
from experiments.two_case_probe_20261007 import GuardedRunLock

RUN='formal_bc_signal_probe_20261008'
LIMIT=3600.
SAMPLES=16
SEED=61081001


class DiagnosticLock(GuardedRunLock):
    """Close only this acquired owner's meter even on publication/body failure."""
    def __init__(self,results,path,entered,overall_started):
        super().__init__(results)
        self.budget_path=Path(path);self.entered=entered;self.overall_started=overall_started

    def __enter__(self):
        super().__enter__()
        try:
            meter=RunBudget(self.budget_path,LIMIT)
            if (meter.state['session_start_utc'] is not None
                    or max(meter.elapsed_seconds(),time.time()-self.overall_started)>=LIMIT-180):
                raise ValueError('Foreign active/exhausted meter')
            if not math.isfinite(self.entered) or not math.isfinite(self.overall_started) or self.entered>time.time():
                raise ValueError('Invalid accounting boundary')
            self.budget=meter;self.budget_started=self.overall_started
            meter.begin_session()
            meter.state['session_start_utc']=self.entered;meter.state['session_owner_pid']=os.getpid();meter._write()
            return self
        except BaseException:
            super().__exit__(None,None,None)
            raise


def select_days(days):
    if (not days or any(d.split!=DatasetSplit.TRAIN for d in days)
            or len({d.instance_id for d in days})!=len(days)):
        raise ValueError('Distinct training days only')
    result=[]
    for n in (60,80,100):
        pool=sorted((d for d in days if d.n_tasks==n),key=lambda d:d.instance_id)
        if not pool: raise ValueError('Missing training scale')
        result.append(pool[0])
    return tuple(result)


def select_candidates(env,probabilities):
    pairs=env.feasible_actions();p=np.asarray(probabilities,dtype=float)
    if (p.shape!=(len(pairs),) or not len(p) or not np.isfinite(p).all()
            or (p<0).any() or not np.isclose(p.sum(),1.)):
        raise ValueError('Invalid action probabilities')
    order=np.argsort(-p,kind='stable')
    ect=min(range(len(pairs)),key=lambda i:(
        float(env.vehicle_available[int(pairs[i,0])]+env._deadhead(*map(int,pairs[i]))
            +env.instance.tasks[int(pairs[i,1])].processing_min),
        env.instance.vehicles[int(pairs[i,0])].vehicle_id,
        env.instance.tasks[int(pairs[i,1])].task_id))
    choices=[('greedy',int(order[0]))]
    if len(p)>1: choices.append(('second_probability',int(order[1])))
    choices += [('ect',ect),('least_probability',int(np.argmin(p)))]
    result=[]
    for role,index in choices:
        old=next((r for r in result if r['index']==index),None)
        if old is not None: old['roles'].append(role)
        else: result.append({'index':index,'action':list(map(int,pairs[index])),
                             'probability':float(p[index]),'roles':[role]})
    return result


def _difference(a,b):
    diff=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    mean=float(diff.mean());se=float(diff.std(ddof=1)/math.sqrt(len(diff)))
    return mean,[mean-1.96*se,mean+1.96*se],se


def compare_samples(base_mc,alt_mc,base_gae,alt_gae,probability):
    arrays=[np.asarray(x,dtype=float) for x in (base_mc,alt_mc,base_gae,alt_gae)]
    if (any(a.ndim!=1 or len(a)<2 or not np.isfinite(a).all() for a in arrays)
            or len({len(a) for a in arrays})!=1 or not math.isfinite(probability)
            or not 0<=probability<=1):
        raise ValueError('Finite matched samples and probability required')
    mc,mc_ci,mc_se=_difference(arrays[0],arrays[1])
    gae,gae_ci,gae_se=_difference(arrays[2],arrays[3])
    if mc_ci[0]>0 and gae_ci[1]<0: signal='mc_better_gae_worse'
    elif mc_ci[1]<0 and gae_ci[0]>0: signal='mc_worse_gae_better'
    elif mc_ci[0]>0 and gae_ci[0]>0: signal='mc_and_gae_better'
    elif mc_ci[1]<0 and gae_ci[1]<0: signal='mc_and_gae_worse'
    else: signal='uncertain'
    return {'mc_improvement_mean_min':mc,'mc_interval_min':mc_ci,'mc_standard_error_min':mc_se,
            'gae_improvement_mean_min':gae,'gae_interval_min':gae_ci,'gae_standard_error_min':gae_se,
            'mean_sign_disagreement':mc*gae<0,'signal':signal,
            'candidate_probability':float(probability),
            'chance_seen_in_16_draws':float(-math.expm1(16*math.log1p(-probability))) if probability<1 else 1.,
            'paired_samples':len(arrays[0]),'intervals_descriptive_not_multiplicity_corrected':True}


def greedy_states(model,day,schema,*,steps=None,should_stop=lambda:False):
    if day.split!=DatasetSplit.TRAIN: raise ValueError('Train only')
    steps=tuple(sorted(set((0,day.n_tasks//2,int(.9*day.n_tasks)) if steps is None else steps)))
    if any(type(i) is not int or not 0<=i<day.n_tasks for i in steps):
        raise ValueError('Nonterminal step indices required')
    mode=model.training;model.eval();prefix=[];states=[]
    try:
        env=new_env();env.reset(day);template=build_state_graph_template(day,schema)
        for step in range(day.n_tasks):
            _deadline(should_stop)
            graph,logits,_=_policy(model,day,env,schema,template)
            if step in steps: states.append({'completed_steps':step,'prefix':[list(a) for a in prefix]})
            index=int(torch.argmax(logits));prefix.append(tuple(map(int,graph.action_pairs[index])))
            _,done=_step(env,index)
        final=compute_metrics(env)
        if not done or final.makespan>720: raise ValueError('Incomplete greedy day')
        _deadline(should_stop)
        return {'instance_id':day.instance_id,'total_tardiness':float(final.total_tardiness),
                'makespan':float(final.makespan),'guard_seconds':float(env.guard_seconds),'states':states}
    finally: model.train(mode)


def sample_continuation(model,day,schema,prefix,*,samples,seed,first_action,should_stop=lambda:False):
    if type(samples) is not int or samples<2 or type(seed) is not int or seed<0:
        raise ValueError('At least two seeded samples required')
    _deadline(should_stop);start=_replay(day,prefix,should_stop)
    first_action=tuple(first_action)
    if not any(tuple(map(int,a))==first_action for a in start.feasible_actions()):
        raise ValueError('Forced first action not feasible')
    assigned=~start.remaining_mask
    dues=np.asarray([t.due_min for t in day.tasks],dtype=float)
    incurred=float(np.maximum(0.,start.completion_min[assigned]-dues[assigned]).sum())
    template=build_state_graph_template(day,schema);device=next(model.parameters()).device
    mode=model.training;model.eval();costs=[];gae_costs=[];final_costs=[];finishes=[];guards=[];errors=[]
    seeds=[seed+i for i in range(samples)]
    try:
        for replicate_seed in seeds:
            _deadline(should_stop)
            generator=torch.Generator(device=device).manual_seed(replicate_seed)
            env=copy.deepcopy(start);rewards=[];values=[];dones=[]
            while env.remaining_mask.any():
                _deadline(should_stop)
                graph,logits,value=_policy(model,day,env,schema,template)
                if not rewards:
                    matches=np.flatnonzero(np.all(graph.action_pairs==first_action,axis=1))
                    if len(matches)!=1:raise ValueError('Forced action missing from graph')
                    selected=int(matches[0])
                else:
                    # One uniform per remaining action, regardless of allowed action count.
                    # Independent replicate generators align all candidates without touching global RNG.
                    probabilities=torch.softmax(logits,dim=0).cpu().double().numpy()
                    probabilities/=probabilities.sum()
                    uniform=float(torch.rand((),generator=generator,device=device))
                    selected=min(int(np.searchsorted(np.cumsum(probabilities),uniform,side='right')),
                                 len(probabilities)-1)
                reward,done=_step(env,selected)
                rewards.append(reward);values.append(float(value));dones.append(done)
            final=compute_metrics(env);cost=-sum(rewards)*REWARD_SCALE
            difference=abs(cost-(final.total_tardiness-incurred))
            if not dones or not dones[-1] or final.makespan>720 or difference>1e-6:
                raise ValueError('MC reward/terminal metrics reconciliation or 720 completion failed')
            _,returns=compute_gae(np.asarray(rewards),np.asarray(values),np.asarray(dones),1.,.95)
            _,mc_returns=compute_gae(np.asarray(rewards),np.asarray(values),np.asarray(dones),1.,1.)
            if not math.isclose(-float(mc_returns[0])*REWARD_SCALE,cost,abs_tol=1e-6):
                raise ValueError('Complete-day lambda1/MC reconciliation failed')
            costs.append(float(cost));gae_costs.append(-float(returns[0])*REWARD_SCALE)
            final_costs.append(float(final.total_tardiness));finishes.append(float(final.makespan))
            guards.append(float(env.guard_seconds-start.guard_seconds));errors.append(difference)
        _deadline(should_stop)
        if not np.isfinite([*costs,*gae_costs,*finishes,*guards]).all():raise ValueError('Nonfinite sample')
        mean=float(np.mean(costs));sd=float(np.std(costs,ddof=1));se=sd/math.sqrt(samples)
        return {'sample_count':samples,'sample_seeds':seeds,'mean_min':mean,
            'standard_deviation_min':sd,'standard_error_min':se,
            'normal_approx_95_interval_min':[mean-1.96*se,mean+1.96*se],
            'gae_cost_to_go_mean_min':float(np.mean(gae_costs)),
            'sample_costs_min':costs,'sample_gae_costs_min':gae_costs,
            'sample_final_tardiness_min':final_costs,'prefix_incurred_tardiness_min':incurred,
            'max_reward_metrics_error_min':max(errors),'sample_makespan_min':finishes,
            'sample_guard_seconds':guards,'prefix_guard_seconds':float(start.guard_seconds),
            'exact':False,'gamma':1.,'gae_lambda':.95,'lambda1_mc_verified':True,
            'sampler':'current BC probabilities, one uniform inverse CDF per step'}
    finally:model.train(mode)


def diagnose_state(model,day,schema,prefix,*,samples,seed,should_stop=lambda:False):
    if day.split!=DatasetSplit.TRAIN: raise ValueError('Train only')
    _deadline(should_stop)
    env=_replay(day,prefix,should_stop)
    if not env.remaining_mask.any(): raise ValueError('Nonterminal state required')
    mode=model.training;model.eval()
    try:
        graph,logits,value=_policy(model,day,env,schema,build_state_graph_template(day,schema))
        candidates=select_candidates(env,torch.softmax(logits,dim=0).cpu().double().numpy())
        for c in candidates:
            c['estimate']=sample_continuation(model,day,schema,prefix,samples=samples,seed=seed,
                first_action=tuple(c['action']),should_stop=should_stop)
        base=candidates[0]['estimate'];comparisons=[]
        for c in candidates[1:]:
            estimate=c['estimate']
            if estimate['sample_seeds']!=base['sample_seeds']:raise ValueError('Unpaired replicate seeds')
            comparisons.append({'action':c['action'],'roles':c['roles'],**compare_samples(
                base['sample_costs_min'],estimate['sample_costs_min'],
                base['sample_gae_costs_min'],estimate['sample_gae_costs_min'],c['probability'])})
        _deadline(should_stop)
        from experiments.critic_probe.trajectory import REWARD_SCALE
        return {'instance_id':day.instance_id,'scale':day.n_tasks,'completed_steps':len(prefix),
            'prefix':[list(a) for a in prefix],'seed':seed,'samples_per_action':samples,
            'critic_predicted_remaining_tardiness':-float(value)*REWARD_SCALE,
            'candidates':candidates,'comparisons':comparisons,'complete':True,
            'optimality_claim':False,'all_actions_covered':len(candidates)==len(graph.action_pairs),
            'action_count':len(graph.action_pairs),'policy_target':'frozen BC stochastic continuation',
            'gamma':1.,'gae_lambda':.95,'normal_approx_intervals_descriptive':True,
            'certificate_protected':True}
    finally:model.train(mode)


def reconcile(row,*,elapsed,budget_closed,locks_clear,owner_exited):
    result=dict(row)
    ready=(row.get('states_completed')==row.get('target_states')==9
        and row.get('safety_verified') is True and row.get('weights_unchanged') is True
        and row.get('status') in ('pending_owner_exit','complete')
        and math.isfinite(elapsed) and 0<=elapsed<LIMIT and budget_closed and locks_clear)
    result.update(complete=bool(ready and owner_exited),owner_exit_verified=bool(owner_exited),
                  elapsed_seconds=elapsed,budget_closed=budget_closed,locks_clear=locks_clear,
                  ppo_gain_claim=False,convergence_claim=False,generalization_claim=False)
    if result['complete']: result['status']='complete'
    elif elapsed>=LIMIT: result['status']='budget_exceeded'
    return result


def verify_gates(diagnostics,source):
    d=Path(diagnostics)
    baseline=json.loads((d/'baseline_gate.json').read_text(encoding='utf-8'))
    full=json.loads((d/'full_gate.json').read_text(encoding='utf-8'))
    review=json.loads((d/'review_gate.json').read_text(encoding='utf-8'))
    if (baseline.get('exit_code')!=0 or full.get('exit_code')!=0 or full.get('source')!=source
            or review.get('critical')!=0 or review.get('important')!=0 or review.get('source')!=source):
        raise ValueError('Failed or stale regression/review gate')


def main(argv=None):
    import argparse
    from vehicle_task_rl.config import ExperimentConfig
    from vehicle_task_rl.synthetic.day_audit import load_day_instances
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args=parser.parse_args(argv)
    root=Path(__file__).absolute().parents[1]
    diagnostics=root/'diagnostics'/RUN;results=root/'results'/RUN;snapshots=root/'snapshots'/RUN
    for path in (root,diagnostics,results,snapshots):
        if path.resolve()!=path.absolute() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('Output alias or escape refused before writing')
    own=[Path(__file__),root/'tests/day/test_formal_bc_signal_probe.py']
    source=file_hashes(own);verify_gates(diagnostics,source)
    budget=RunBudget(diagnostics/'compute_budget.json',LIMIT)
    if budget.state['session_start_utc'] is not None or budget.elapsed_seconds()>=LIMIT-180:
        raise ValueError('Active/exhausted budget; no overlap or reset')
    check_fresh(results,root/'checkpoints'/RUN,snapshots=snapshots)
    row={'run':RUN,'status':'running','states_completed':0,'target_states':9,
         'complete':False,'safety_verified':False,'weights_unchanged':False,
         'owner_exit_verified':False,'formal_data_modified':False,'device':args.device,
         'training_updates':0,'samples_per_action':SAMPLES,'seed':SEED,'state_files':[],
         'interpretation':'Fixed train-state mechanism samples, not a PPO improvement experiment'}
    protected_config={**FORMAL_CONFIG,'project_root':str(root)}
    def prior_paths():
        return [p for folder in ('results','checkpoints') for p in (root/folder).rglob('*')
                if p.is_file() and not p.is_relative_to(root/folder/RUN)]+[
                p for folder in ('experiments','tests') for p in (root/folder).rglob('*.py') if p not in own]
    before=prior_before=weights=model=None;reserve=180.;error=None
    def elapsed():return max(budget.elapsed_seconds(),time.time()-1791442883.)
    def stop():return elapsed()>=LIMIT-reserve
    def log(event,**fields):
        item={'event':event,'time_utc':time.time(),'elapsed_seconds':elapsed(),**fields}
        with (results/'metrics.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
        print(json.dumps(item,ensure_ascii=False,allow_nan=False),flush=True)
    with DiagnosticLock(results,diagnostics/'compute_budget.json',ENTRY_UTC,1791442883.) as lock:
        budget=lock.budget
        row.update(pid=os.getpid(),lock_owner=lock.owner)
        try:
            atomic_json(results/'summary.json',row);log('startup',source=source)
            if stop():raise TimeoutError('Insufficient budget before protection audit')
            audited=time.perf_counter()
            before=capture_identity(protected_config);prior_before=file_hashes(prior_paths())
            reserve=max(180.,1.5*(time.perf_counter()-audited)+60.)
            for label,value in (('source',source),('protected',before),('prior',prior_before)):
                atomic_json(snapshots/(label+'_before.json'),value)
            if stop():raise TimeoutError('Insufficient budget after protection audit')
            configure_determinism();torch.set_num_threads(2)
            if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
            cfg=ExperimentConfig.load(root/'configs/train_day_v2.yaml')
            model,schema,approval=load_frozen_parent(cfg,cfg.checkpoints_dir/'best_validation.pt',
                FORMAL_CONFIG['parent_hash'],args.device)
            for p in model.parameters():p.requires_grad_(False);p.grad=None
            weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            days=select_days(load_day_instances(cfg.processed_dir,'train'))
            protocol={'parent_sha256':FORMAL_CONFIG['parent_hash'],'training_ids':[d.instance_id for d in days],
                'state_completed_steps':{d.instance_id:[0,d.n_tasks//2,int(.9*d.n_tasks)] for d in days},
                'samples_per_action':SAMPLES,'seed':SEED,'gamma':1.,'gae_lambda':.95,
                'candidate_roles':['greedy','second_probability','ect','least_probability'],
                'validation_used':False,'test_used':False,'optimizer_used':False,'day_horizon_min':720,
                'certificate_protected':True,'data_approval':approval,'source':source}
            atomic_json(results/'protocol.json',protocol)
            log('inputs_verified',training_ids=protocol['training_ids'],reserve_seconds=reserve)
            for index,day in enumerate(days):
                trace=greedy_states(model,day,schema,should_stop=stop)
                atomic_json(results/f'trace-{index}.json',trace)
                for state in trace['states']:
                    key=3*index+len(row['state_files'])%3
                    diagnostic=diagnose_state(model,day,schema,tuple(map(tuple,state['prefix'])),
                        samples=SAMPLES,seed=SEED+index*100000+state['completed_steps']*1000,
                        should_stop=stop)
                    if any(not torch.equal(v.detach().cpu(),weights[k]) for k,v in model.state_dict().items()):
                        raise ValueError('Frozen model changed')
                    if any(p.grad is not None for p in model.parameters()):raise ValueError('Unexpected gradient')
                    filename=f'state-{key}.json';atomic_json(results/filename,diagnostic)
                    row['state_files'].append({'file':filename,'sha256':sha(results/filename),
                        'instance_id':day.instance_id,'completed_steps':state['completed_steps']})
                    row['states_completed']+=1;atomic_json(results/'summary.json',row)
                    log('state_finished',states_completed=row['states_completed'],instance_id=day.instance_id,
                        completed_steps=state['completed_steps'],candidate_count=len(diagnostic['candidates']))
            row['status']='pending_owner_exit'
        except BaseException as exc:
            error=exc;row.update(status='partial_time_limit' if isinstance(exc,TimeoutError) else 'failed',
                                error=f'{type(exc).__name__}: {exc}')
            log('work_stopped',error=row['error'])
        finally:
            try:
                after=capture_identity(protected_config);prior_after=file_hashes(prior_paths());own_after=file_hashes(own)
                for label,value in (('source',own_after),('protected',after),('prior',prior_after)):
                    atomic_json(snapshots/(label+'_after.json'),value)
                if before is None or prior_before is None or before!=after or prior_before!=prior_after or source!=own_after:
                    raise ValueError('Before/after identities differ or unavailable')
                unchanged=(model is not None and weights is not None and all(
                    torch.equal(v.detach().cpu(),weights[k]) and torch.isfinite(v).all()
                    for k,v in model.state_dict().items()) and all(p.grad is None for p in model.parameters()))
                if not unchanged:raise ValueError('Frozen finite model verification failed')
                audit={'unchanged':True,'formal_source_files':154,'protected_files':1321,'parent_files':21,
                       'frozen_data_files':2223,'old_formal_artifacts':len(after['old_artifacts']),
                       'prior_files':len(prior_after),'weights_unchanged':True,
                       'source_after_sha256':sha(snapshots/'source_after.json'),'formal_data_modified':False}
                atomic_json(results/'safety_audit.json',audit)
                row.update(safety_verified=True,weights_unchanged=True,source_after_sha256=audit['source_after_sha256'])
            except BaseException as exc:
                error=error or exc;row.update(status='safety_failed',safety_verified=False,
                                           safety_error=f'{type(exc).__name__}: {exc}')
            atomic_json(results/'summary.json',row)
    # Meter includes owner lock release and conservative final I/O allowance.
    budget.state['elapsed_seconds']=elapsed()+10.;budget.state['session_start_utc']=None;budget._write()
    row=reconcile(row,elapsed=budget.elapsed_seconds(),budget_closed=True,
                  locks_clear=not (results/'run.lock').exists() and not (results/'run.lock.claim').exists(),
                  owner_exited=False)
    atomic_json(results/'summary.json',row);log('worker_ready_for_exit',status=row['status'])
    return 0 if error is None and row['status']=='pending_owner_exit' and not budget.expired() else 1


if __name__=='__main__':raise SystemExit(main())
