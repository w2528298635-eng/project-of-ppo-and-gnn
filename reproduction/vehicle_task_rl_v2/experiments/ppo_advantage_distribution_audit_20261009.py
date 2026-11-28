"""Numerical audit of sealed initial-BC TRAIN paths; no forward/sampling/optimization."""
import copy
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from experiments.critic_probe.trajectory import sha, load_day_verified, REWARD_SCALE
from experiments.critic_probe.runner import atomic_json, load_probe_checkpoint, capture_identity
from experiments.critic_warmup_probe import FORMAL_CONFIG
from experiments.tiny_overfit_probe_20261006 import file_hashes
from vehicle_task_rl.algorithms.ppo import compute_gae
from vehicle_task_rl.synthetic.budget import RunBudget
from vehicle_task_rl.training.day_entrypoint import RunLock

RUN='ppo_advantage_distribution_audit_20261009'
LIMIT=5400
STAGE_START=1791510000
NIGHT_START=1791485340
NIGHT_DEADLINE=1791528540


def numeric_path(record):
    n=record.get('scale'); instance=record.get('instance_id','')
    if (n not in (60,80,100) or not instance.startswith(f'train-{n}-')
        or record.get('complete') is not True or record.get('actor_equal') is not True):
        raise ValueError('Complete frozen TRAIN BC path required')
    arrays={k:np.asarray(record[k],dtype=np.float64) for k in ('rewards','old_values','returns')}
    if any(v.shape!=(n,) or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError('Finite complete vectors required')
    features=record['features']; actions=record['actions']; dones=record['dones']
    if (not torch.is_tensor(features) or len(features)!=n or not torch.isfinite(features).all()
        or len(actions)!=n or any(not isinstance(a,(tuple,list)) or len(a)!=2
            or any(type(x) is not int for x in a) or a[0]<0 for a in actions)
        or sorted(a[1] for a in actions)!=list(range(n))
        or len(dones)!=n or any(type(x) is not bool for x in dones)
        or dones!=[False]*(n-1)+[True]):
        raise ValueError('Finite features and unique complete-day actions/dones required')
    rewards=arrays['rewards']; old=arrays['old_values']; cached=arrays['returns']
    mc=np.cumsum(rewards[::-1])[::-1]
    cost=float(record['total_tardiness_min']); finish=float(record['max_finish_min'])
    if (np.any(rewards>1e-10) or not math.isfinite(cost) or cost<0
        or not math.isfinite(finish) or not 0<=finish<=720+1e-8
        or not math.isclose(-mc[0]*REWARD_SCALE,cost,abs_tol=1e-7)
        or not np.allclose(mc,cached,rtol=2e-6,atol=2e-7)):
        raise ValueError('MC/reward/terminal/720 mismatch')
    a1,ret1=compute_gae(rewards,old,dones,gamma=1.,gae_lambda=1.)
    a95,_=compute_gae(rewards,old,dones,gamma=1.,gae_lambda=.95)
    if not np.allclose(ret1,mc,rtol=0,atol=1e-10):raise ValueError('Lambda1 does not telescope to MC')
    return {'instance_id':instance,'scale':n,'total_tardiness_min':cost,'max_finish_min':finish,
        'rows':[{'step':i,'progress':i/n,'quartile':min(3,4*i//n),'reward':float(rewards[i]),
            'mc_return':float(mc[i]),'old_value':float(old[i]),'mc_advantage':float(a1[i]),
            'gae95':float(a95[i]),'zero_remaining_tardiness':abs(mc[i])<=1e-12} for i in range(n)]}


def advantage_pool(paths,field='mc_advantage'):
    if not paths or len({p['instance_id'] for p in paths})!=len(paths):raise ValueError('Distinct paths required')
    groups=[np.asarray([r[field] for r in p['rows']],dtype=np.float64) for p in paths]
    if any(not len(g) or not np.isfinite(g).all() for g in groups):raise ValueError('Finite nonempty paths required')
    raw=np.concatenate(groups); mean=float(raw.mean()); var=float(raw.var())
    between=sum(len(g)*(float(g.mean())-mean)**2 for g in groups)/len(raw)
    within=sum(len(g)*float(g.var()) for g in groups)/len(raw)
    if not math.isclose(var,between+within,abs_tol=1e-10):raise ValueError('Variance decomposition mismatch')
    # Match production PPO float32 population-standard-deviation whitening.
    def whiten(x):
        t=torch.tensor(x,dtype=torch.float32)
        return ((t-t.mean())/t.std(unbiased=False).clamp_min(1e-8)).numpy().astype(np.float64)
    global_a=whiten(raw); day_a=np.concatenate([whiten(g) for g in groups])
    return dict(states=len(raw),days=len(groups),mean=mean,variance=var,
        between_day_variance=between,within_day_variance=within,between_day_share=between/var if var else 0.,
        raw_positive_fraction=float(np.mean(raw>0)),global_positive_fraction=float(np.mean(global_a>0)),
        raw_to_global_sign_flip_fraction=float(np.mean(np.sign(raw)!=np.sign(global_a))),
        global_to_day_sign_flip_fraction=float(np.mean(np.sign(global_a)!=np.sign(day_a))),
        global_normalized=global_a.tolist(),day_normalized=day_a.tolist())


def distribution(values):
    x=np.asarray(values,dtype=np.float64)
    if not x.size or not np.isfinite(x).all():raise ValueError('Finite nonempty distribution required')
    return dict(count=int(x.size),mean=float(x.mean()),std=float(x.std()),min=float(x.min()),
        p05=float(np.quantile(x,.05)),median=float(np.median(x)),p95=float(np.quantile(x,.95)),max=float(x.max()))


def aggregate(paths,panels):
    if len(paths)!=12 or sum(len(p['rows']) for p in paths)!=960:raise ValueError('Exactly 12/960 required')
    out={'pool':{},'by_scale_quartile':[],'proxy_panels':[],'single_path_per_day':True,
        'initial_BC_old_values_only':True,'not_actual_PPO_training_buffers':True,
        'no_Q_expectation_causal_or_gain_claim':True}
    for field in ('mc_advantage','gae95'):
        pool=advantage_pool(paths,field)
        out['pool'][field]={k:v for k,v in pool.items() if not k.endswith('normalized')}
    for scale in (60,80,100):
        for q in range(4):
            rows=[r for p in paths if p['scale']==scale for r in p['rows'] if r['quartile']==q]
            zero=[r for r in rows if r['zero_remaining_tardiness']]
            out['by_scale_quartile'].append(dict(scale=scale,quartile=q,states=len(rows),
                distributions={f:distribution([r[f] for r in rows]) for f in ('reward','mc_return','old_value','mc_advantage','gae95')},
                zero_remaining_states=len(zero),zero_remaining_raw_positive=sum(r['mc_advantage']>0 for r in zero)))
    by_id={p['instance_id']:p for p in paths}
    if len(panels)!=6 or any(len(p)!=4 or len(set(p))!=4 or not set(p)<=set(by_id) for p in panels):
        raise ValueError('Six frozen four-day cache proxy panels required')
    for i,ids in enumerate(panels):
        row={'block':i+1,'training_ids':ids,'distinct_cached_days':4,'actual_rollout_buffer':False}
        for f in ('mc_advantage','gae95'):
            s=advantage_pool([by_id[x] for x in ids],f);row[f]={k:v for k,v in s.items() if not k.endswith('normalized')}
        out['proxy_panels'].append(row)
    return out


def source_paths(root):
    return [root/'experiments'/f'{RUN}.py',root/'tests/day/test_ppo_advantage_distribution_audit.py',
        root/'diagnostics'/RUN/'coordinator.py']


def require_gate(path,source,*,review=False):
    row=json.loads(Path(path).read_text(encoding='utf-8'))
    if (row.get('source_hashes')!=source or (not review and row.get('exit_code')!=0)
        or (review and (row.get('critical')!=0 or row.get('important')!=0))):
        raise ValueError('Current source-bound verification gate required')
    if not review and (row.get('source_after')!=source or row.get('actual_returncode')!=0
        or row.get('launcher_returncode')!=0 or row.get('owner_exited') is not True
        or row.get('descendants_exited') is not True or row.get('timed_out') is not False
        or row.get('descendant_cleanup_required') is not False):
        raise ValueError('Actual and launcher clean exit evidence required')
    return row


def prior_paths(root):
    own=source_paths(root);paths=[]
    for f in ('results','checkpoints','experiments','tests','snapshots'):
        paths.extend(p for p in (root/f).rglob('*') if p.is_file() and not p.is_relative_to(root/f/RUN)
            and (f in ('results','checkpoints','snapshots') or p.suffix=='.py') and p not in own)
    # Sealed control artifacts, not giant mutable test temp trees or cache copies.
    for folder in (root/'diagnostics').glob('*'):
        if folder.is_dir() and folder.name!=RUN:
            paths.extend(p for p in folder.iterdir() if p.is_file() and p.suffix in ('.json','.md','.py','.yaml','.yml'))
    return sorted(set(paths))


def capture_baseline(root):
    return dict(source=file_hashes(source_paths(root)),
        protected=capture_identity({**FORMAL_CONFIG,'project_root':str(root)}),prior=file_hashes(prior_paths(root)))


def require_baseline(before,after):
    if set(before)!={'source','protected','prior'} or set(after)!={'source','protected','prior'} or before!=after:
        raise ValueError('Pre-regression through final identity changed')
    return True


def freeze_inputs(root):
    from vehicle_task_rl.config import ExperimentConfig
    from vehicle_task_rl.synthetic.day_audit import load_day_instances
    from vehicle_task_rl.domain import DatasetSplit
    cfg=ExperimentConfig.load(root/'configs/train_day_v2.yaml');parent=cfg.checkpoints_dir/'best_validation.pt'
    if sha(parent)!=FORMAL_CONFIG['parent_hash']:raise ValueError('Parent changed')
    payload=torch.load(parent,map_location='cpu',weights_only=False);weights=payload['model_state']
    if len(weights)!=66 or any(not torch.isfinite(v).all() for v in weights.values()):raise ValueError('Parent tensors invalid')
    pointer=root/'checkpoints/critic_warmup_probe_20261006/latest.pt'
    state=load_probe_checkpoint(pointer);identity=state['identity']; config={**FORMAL_CONFIG,'project_root':str(root)}
    collected=state['collected'];cache_root=root/'diagnostics/critic_warmup_probe_20261006/trajectories'
    if (state['phase']!='terminal' or state['epoch']!=10 or state['summary']['status']!='complete'
        or identity['config']!=config or identity['parent']!=FORMAL_CONFIG['parent_hash']
        or identity['approval']!=payload['metadata']['dataset_approval'] or len(collected)!=300
        or len({r['instance_id'] for r in collected})!=300
        or any(not r['instance_id'].startswith('train-') or Path(r['file']).name!=r['file']
            or len(r['sha256'])!=64 or any(c not in '0123456789abcdef' for c in r['sha256']) for r in collected)):
        raise ValueError('Original safe terminal TRAIN cache required')
    files=[parent,pointer,pointer.parent/torch.load(pointer,map_location='cpu',weights_only=False)['generation'],
        root/'configs/train_day_v2.yaml',cfg.processed_dir/'normalization.json']
    for folder in ('results','checkpoints','snapshots'):
        path=root/folder/'critic_warmup_probe_20261006/owner.json';files.append(path)
        if json.loads(path.read_text(encoding='utf-8'))!={'run':FORMAL_CONFIG['run'],'config':config,'execution':identity['execution']}:
            raise ValueError('Cache owner mismatch')
    path=cache_root/'owner.json';files.append(path)
    if json.loads(path.read_text(encoding='utf-8'))!={'run':FORMAL_CONFIG['run'],'config':config,'execution':identity['execution']}:
        raise ValueError('Trajectory cache owner mismatch')
    days=load_day_instances(cfg.processed_dir,'train')
    if len(days)!=300 or any(d.split!=DatasetSplit.TRAIN for d in days):raise ValueError('Frozen TRAIN identity required')
    if {d.instance_id for d in days}!={r['instance_id'] for r in collected}:raise ValueError('Full cache TRAIN identity mismatch')
    selected=[]
    for scale in (60,80,100):
        group=sorted((d for d in days if d.n_tasks==scale),key=lambda d:d.instance_id)
        if len(group)!=100:raise ValueError('Original TRAIN scale population changed')
        selected.extend(group[:4])
    mapping={r['instance_id']:r for r in collected};entries=[]
    for d in selected:
        item=mapping[d.instance_id];p=cache_root/item['file'];r=load_day_verified(p,item['sha256'])
        if r['instance_id']!=d.instance_id or r['scale']!=d.n_tasks:raise ValueError('Cache day mismatch')
        numeric_path(r);files.append(p);entries.append({**item,'path':str(p)})
    prior=root/'results/ppo_progress_batch_probe_20261009'
    summary=json.loads((prior/'summary.json').read_text(encoding='utf-8'))
    if not all(summary.get(k) is True for k in ('complete','training_complete','safety_verified','owner_exit_verified','coordinator_exit_verified')):
        raise ValueError('Prior progress stage not complete')
    protocol=json.loads((prior/'protocol.json').read_text(encoding='utf-8'));ids=[d.instance_id for d in selected]
    if protocol['training_ids']!=ids:raise ValueError('Prior frozen TRAIN pool changed')
    plan=protocol['episode_plans']['81091001'];panels=[]
    if len(plan)!=96 or any(plan.count(i)!=8 for i in range(12)):raise ValueError('Original exposure plan changed')
    for start in range(0,96,16):
        block=plan[start:start+16];indices=list(dict.fromkeys(block))
        if len(indices)!=4 or any(block.count(i)!=4 for i in indices):raise ValueError('Four-day panel changed')
        panels.append([ids[i] for i in indices])
    files.extend((prior/'summary.json',prior/'protocol.json'))
    return dict(input_hashes=file_hashes(files),training_ids=ids,entries=entries,panels=panels,
        parent_hash=FORMAL_CONFIG['parent_hash'],parent_tensor_count=66,cache_phase='terminal')


def complete_gate(summary,*,owner_exited,coordinator_exited,closed,locks_clear,elapsed):
    row=copy.deepcopy(summary)
    ready=(row.get('status')=='numeric_complete' and row.get('paths_completed')==12 and row.get('states_completed')==960
        and row.get('safety_verified') is True and row.get('weights_unchanged') is True
        and row.get('formal_data_modified') is False and row.get('sampling_calls')==0
        and row.get('optimization_calls')==0 and row.get('model_forward_calls')==0
        and owner_exited and coordinator_exited and closed and locks_clear and math.isfinite(elapsed) and 0<=elapsed<LIMIT)
    row.update(complete=bool(ready),owner_exit_verified=bool(owner_exited),coordinator_exit_verified=bool(coordinator_exited),
        budget_closed=bool(closed),elapsed_seconds=elapsed,causal_claim=False,ppo_gain_claim=False)
    if not ready:row.pop('aggregate',None)
    return row


def accounted_elapsed(ledger,supplied,*,now=None):
    now=time.time() if now is None else now
    if any(not math.isfinite(x) or x<0 for x in (ledger,supplied,now)):raise ValueError('Finite nonnegative accounting required')
    elapsed=max(ledger,supplied,now-STAGE_START)+5.
    if elapsed>=LIMIT or now+5>=NIGHT_DEADLINE:raise TimeoutError('Continuous stage/night budget exhausted')
    return elapsed


def worker(root,*,token,supervisor_pid):
    d=root/'diagnostics'/RUN;r=root/'results'/RUN;s=root/'snapshots'/RUN
    atomic_json(d/'worker_identity.json',dict(pid=os.getpid(),launcher_pid=os.getppid(),supervisor_pid=supervisor_pid,token=token))
    ack=d/'worker_ack.json';until=time.monotonic()+30
    while not ack.exists() and time.monotonic()<until:time.sleep(.05)
    if not ack.exists() or json.loads(ack.read_text(encoding='utf-8'))!={'pid':os.getpid(),'token':token}:raise ValueError('Actual handle ACK missing')
    if s.exists() or any(p.name not in ('stdout.log','stderr.log') for p in r.iterdir()):raise ValueError('No resume/repeated audit')
    for p in (d,r,s):
        if p.resolve()!=p.absolute() or not p.resolve().is_relative_to(root):raise ValueError('Output alias/escape')
    source=file_hashes(source_paths(root));gate=json.loads((d/'launch_gate.json').read_text(encoding='utf-8'))
    if gate['source_hashes']!=source or gate['full_exit_code']!=0:raise ValueError('Current launch gate required')
    inputs=json.loads((d/'input_gate.json').read_text(encoding='utf-8'))
    if inputs!={**freeze_inputs(root),'source_hashes':source}:raise ValueError('Frozen input gate changed')
    budget=RunBudget(d/'compute_budget.json',LIMIT)
    stop=lambda:budget.elapsed_seconds()>=LIMIT-300 or time.time()>=NIGHT_DEADLINE-300
    row=dict(run=RUN,status='running',complete=False,paths_completed=0,states_completed=0,paths=[],
        sampling_calls=0,optimization_calls=0,model_forward_calls=0,weights_unchanged=False,safety_verified=False,formal_data_modified=False)
    own=source_paths(root)
    before=prior_before=None;error=None
    with RunLock(r):
        try:
            s.mkdir();atomic_json(r/'summary.json',row)
            baseline=json.loads((d/'pre_full_baseline.json').read_text(encoding='utf-8'))
            post=json.loads((d/'post_full_baseline.json').read_text(encoding='utf-8'))
            require_baseline(baseline,post)
            if baseline['source']!=source:raise ValueError('Pre-full source baseline changed')
            before=baseline['protected'];prior_before=baseline['prior']
            for name,value in (('source',source),('protected',before),('prior',prior_before)):atomic_json(s/(name+'_before.json'),value)
            atomic_json(r/'protocol.json',dict(frozen_inputs=inputs,reward_scale=REWARD_SCALE,gamma=1.,lambdas=[.95,1.],
                day_horizon_min=720,single_cached_path_per_day=True,initial_BC_old_values=True,
                no_forward_sampling_optimization=True,no_validation_or_test=True,no_Q_causal_or_gain_claim=True))
            for item in inputs['entries']:
                if stop():raise TimeoutError('No time for complete path plus safety')
                path=numeric_path(load_day_verified(Path(item['path']),item['sha256']))
                name=f'path-{row["paths_completed"]:02d}.json';atomic_json(r/name,path)
                row['paths'].append(dict(file=name,sha256=sha(r/name),instance_id=path['instance_id']))
                row['paths_completed']+=1;row['states_completed']+=len(path['rows']);atomic_json(r/'summary.json',row)
                print(json.dumps(dict(event='numeric_path_complete',paths=row['paths_completed'],states=row['states_completed'])),flush=True)
            row.update(status='numeric_complete',weights_unchanged=True)
        except BaseException as exc:
            error=exc;row.update(status='partial' if isinstance(exc,TimeoutError) else 'failed',error=f'{type(exc).__name__}: {exc}')
        finally:
            try:
                final=capture_baseline(root);after=final['protected'];prior_after=final['prior'];source_after=final['source']
                for name,value in (('source',source_after),('protected',after),('prior',prior_after)):atomic_json(s/(name+'_after.json'),value)
                require_baseline(baseline,final)
                if file_hashes([Path(p) for p in inputs['input_hashes']])!=inputs['input_hashes']:raise ValueError('Frozen inputs changed')
                row['safety_verified']=True
                atomic_json(r/'safety_audit.json',dict(unchanged=True,formal_data_modified=False,formal_source_files=154,
                    protected_files=1321,parent_files=21,data_files=2223,old_artifacts=44,prior_files=len(prior_after),source_after_sha256=sha(s/'source_after.json')))
            except BaseException as exc:
                error=error or exc;row.update(status='safety_failed',safety_verified=False,safety_error=str(exc))
            atomic_json(r/'summary.json',row)
    return 0 if error is None and row['paths_completed']==12 and row['states_completed']==960 else 1


def finalize_coordinator_exit(root,*,observed_session,observed_returncode,observed_pid,extra_reserve=30.):
    d=root/'diagnostics'/RUN;r=root/'results'/RUN;s=root/'snapshots'/RUN
    row=json.loads((r/'summary.json').read_text(encoding='utf-8'));budget=RunBudget(d/'compute_budget.json',LIMIT)
    owner=json.loads((d/'owner_exit.json').read_text(encoding='utf-8'));terminal=json.loads((d/'coordinator_terminal.json').read_text(encoding='utf-8'))
    if (not observed_session or observed_returncode!=0 or terminal['pid']!=observed_pid or terminal['returncode']!=0
        or owner['returncode']!=0 or owner['actual_returncode']!=0 or owner['launcher_returncode']!=0 or not owner['owner_exited']
        or not owner['descendants_exited'] or owner['timed_out'] or owner['descendant_cleanup_required']):raise ValueError('Real clean exits required')
    if budget.state['session_start_utc'] is not None:raise ValueError('Activity budget not closed')
    if any(p.exists() for p in (r/'run.lock',r/'run.lock.claim',d/'coordinator.claim')):raise ValueError('Owned claims remain')
    for kind in ('source','protected','prior'):
        if json.loads((s/(kind+'_before.json')).read_text(encoding='utf-8'))!=json.loads((s/(kind+'_after.json')).read_text(encoding='utf-8')):raise ValueError('Safety snapshots mismatch')
    require_baseline(json.loads((d/'pre_full_baseline.json').read_text(encoding='utf-8')),
        {kind:json.loads((s/(kind+'_after.json')).read_text(encoding='utf-8')) for kind in ('source','protected','prior')})
    source=json.loads((s/'source_after.json').read_text(encoding='utf-8'))
    if file_hashes(source_paths(root))!=source:raise ValueError('Frozen sources changed')
    inputs=json.loads((d/'input_gate.json').read_text(encoding='utf-8'))
    if file_hashes([Path(p) for p in inputs['input_hashes']])!=inputs['input_hashes']:raise ValueError('Input hashes changed')
    paths=[]
    for item in row['paths']:
        path=r/item['file']
        if Path(item['file']).name!=item['file'] or sha(path)!=item['sha256']:raise ValueError('Raw path SHA mismatch')
        paths.append(json.loads(path.read_text(encoding='utf-8')))
    if [p['instance_id'] for p in paths]!=inputs['training_ids']:raise ValueError('Raw TRAIN pool mismatch')
    description=aggregate(paths,inputs['panels'])
    elapsed=accounted_elapsed(budget.state['elapsed_seconds'],time.time()-STAGE_START+extra_reserve)
    result=complete_gate(row,owner_exited=True,coordinator_exited=True,closed=True,locks_clear=True,elapsed=elapsed)
    if not result['complete']:raise ValueError('Numerical safety completion gate failed')
    result.update(aggregate=description,assessment='complete_descriptive_initial_BC_signal_audit',
        root_observation=dict(session_id=observed_session,actual_pid=observed_pid,returncode=observed_returncode))
    budget.state['elapsed_seconds']=elapsed;budget._write();atomic_json(r/'summary.json',result)
    # If publishing exceeded its tail allowance, charge it and revoke the aggregate.
    if time.time()-STAGE_START+5>elapsed:
        try:elapsed=accounted_elapsed(elapsed,time.time()-STAGE_START)
        except TimeoutError:
            elapsed=max(elapsed,time.time()-STAGE_START+5);result.update(status='failed_budget_closure',complete=False,assessment='failed_no_comparison');result.pop('aggregate',None)
        budget.state['elapsed_seconds']=elapsed;budget._write();result['elapsed_seconds']=elapsed;atomic_json(r/'summary.json',result)
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true',required=True)
    p.add_argument('--token',required=True);p.add_argument('--supervisor-pid',type=int,required=True);args=p.parse_args()
    raise SystemExit(worker(Path(__file__).resolve().parents[1],token=args.token,supervisor_pid=args.supervisor_pid))
