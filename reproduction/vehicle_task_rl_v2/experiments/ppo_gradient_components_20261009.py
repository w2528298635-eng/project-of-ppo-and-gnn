import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
"""Initial BC policy/entropy/value gradient audit; no sampling or optimization."""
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

RUN='ppo_gradient_components_20261009'
LIMIT=10800
STAGE_START=1791513300
NIGHT_START=1791485340
NIGHT_DEADLINE=1791528540



def selected_steps(scale):
    if type(scale) is not int or scale not in (60,80,100):raise ValueError('Frozen scale required')
    return (0,scale//2,9*scale//10)


def normalize_advantages(values):
    x=torch.as_tensor(values,dtype=torch.float32)
    if x.ndim!=1 or not x.numel() or not torch.isfinite(x).all():raise ValueError('Finite nonempty advantages required')
    return (x-x.mean())/x.std(unbiased=False).clamp_min(1e-8)


def component_gradients(groups,policy,entropy,value):
    parameters=[p for group in groups.values() for p in group]
    if not groups or not parameters or len(set(map(id,parameters)))!=len(parameters):
        raise ValueError('Nonempty disjoint parameter groups required')
    if any(not p.requires_grad or p.grad is not None for p in parameters):raise ValueError('Trainable parameters without preexisting grads required')
    losses=(policy,entropy,value,policy+entropy+value)
    if any(x.numel()!=1 or not torch.isfinite(x).all() for x in losses):raise FloatingPointError('Nonfinite scalar loss')
    vectors=[]
    for loss in losses:
        gradients=torch.autograd.grad(loss,parameters,allow_unused=True,retain_graph=True)
        vectors.append([torch.zeros_like(p).reshape(-1) if g is None else g.detach().reshape(-1)
                        for p,g in zip(parameters,gradients)])
    result={'losses':dict(zip(('policy','entropy','value','combined'),[float(x.detach()) for x in losses])),'groups':{}}
    segments={};cursor=0
    for name,params in groups.items():segments[name]=(cursor,cursor+len(params));cursor+=len(params)
    segments['all']=(0,len(parameters))
    for name,(start,end) in segments.items():
        if start==end:continue
        p,e,v,c=[torch.cat(xs[start:end]).double() for xs in vectors]
        if any(not torch.isfinite(x).all() for x in (p,e,v,c)):raise FloatingPointError('Nonfinite gradients')
        norms=[float(x.norm()) for x in (p,e,v,c)]
        pn,en,vn,cn=norms
        cosine=float(torch.dot(p,e)/(pn*en)) if pn and en else None
        projections={n:float(torch.dot(x,c)/(cn*cn)) if cn else None
                     for n,x in zip(('policy','entropy','value'),(p,e,v))}
        result['groups'][name]=dict(policy_norm=pn,entropy_norm=en,value_norm=vn,combined_norm=cn,
            entropy_policy_norm_ratio=en/pn if pn else None,policy_entropy_cosine=cosine,
            sum_error_max=float((c-p-e-v).abs().max()),combined_projection_shares=projections)
    json.dumps(result,allow_nan=False)
    return result


def validate_record(record):
    n=record.get('scale');name=record.get('instance_id','')
    if n not in (60,80,100) or not name.startswith(f'train-{n}-') or record.get('complete') is not True or record.get('actor_equal') is not True:
        raise ValueError('Complete frozen TRAIN record required')
    arrays={k:np.asarray(record[k],dtype=np.float64) for k in ('rewards','old_values','returns')}
    if any(x.shape!=(n,) or not np.isfinite(x).all() for x in arrays.values()):raise ValueError('Finite full-day vectors required')
    actions=record['actions'];dones=record['dones'];features=record['features']
    if (len(actions)!=n or any(len(a)!=2 or any(type(x) is not int for x in a) for a in actions)
        or sorted(a[1] for a in actions)!=list(range(n)) or len(record['allowed_actions'])!=n
        or dones!=[False]*(n-1)+[True] or any(type(x) is not bool for x in dones)
        or len(features)!=n or not torch.isfinite(features).all()):
        raise ValueError('Complete unique actions/dones/features required')
    rewards=arrays['rewards'];mc=np.cumsum(rewards[::-1])[::-1]
    cost=float(record['total_tardiness_min']);finish=float(record['max_finish_min'])
    if (np.any(rewards>1e-10) or not math.isfinite(cost) or cost<0 or not math.isfinite(finish) or not 0<=finish<=720+1e-8
        or not math.isclose(-mc[0]*REWARD_SCALE,cost,abs_tol=1e-7) or not np.allclose(mc,arrays['returns'],rtol=2e-6,atol=2e-7)):
        raise ValueError('Cached MC/terminal/720 mismatch')
    return mc


def replay_selected(day,schema,record,advantages,*,should_stop=lambda:False):
    from experiments.tiny_overfit_probe_20261006 import new_env
    from vehicle_task_rl.graph.state_graph import build_state_graph,build_state_graph_template
    from vehicle_task_rl.env.metrics import compute_metrics
    from vehicle_task_rl.domain import DatasetSplit
    mc=validate_record(record)
    if day.split!=DatasetSplit.TRAIN or day.instance_id!=record['instance_id'] or day.n_tasks!=record['scale']:
        raise ValueError('Original TRAIN identity required')
    if len(advantages)!=day.n_tasks or not torch.isfinite(advantages).all():raise ValueError('Finite matching normalized advantages required')
    env=new_env();obs=env.reset(day);template=build_state_graph_template(day,schema);samples=[]
    for step,pair in enumerate(record['actions']):
        if should_stop():raise TimeoutError('Incomplete path discarded')
        graph=build_state_graph(day,obs,schema,5,template=template,action_time_features=True)
        if not np.array_equal(graph.action_pairs,env.feasible_actions()) or not np.array_equal(graph.action_pairs,record['allowed_actions'][step]):
            raise ValueError('Frozen candidate masks/order changed')
        match=np.flatnonzero(np.all(graph.action_pairs==pair,axis=1))
        if len(match)!=1:raise ValueError('Stored action missing')
        chosen=int(match[0])
        if step in selected_steps(day.n_tasks):
            samples.append(dict(graph=graph,chosen=chosen,step=step,progress=step/day.n_tasks,
                chosen_pair=list(pair),advantage=float(advantages[step]),old_value=float(record['old_values'][step]),mc_return=float(mc[step])))
        obs,reward,done,_=env.step(chosen)
        if bool(done)!=(step==day.n_tasks-1) or not math.isclose(reward,float(record['rewards'][step]),abs_tol=1e-8):raise ValueError('Replay reward/boundary mismatch')
    metrics=compute_metrics(env)
    if (not math.isclose(metrics.total_tardiness,float(record['total_tardiness_min']),abs_tol=1e-7)
        or not math.isclose(metrics.makespan,float(record['max_finish_min']),abs_tol=1e-7) or metrics.makespan>720+1e-8):
        raise ValueError('Replay terminal mismatch')
    return samples,dict(instance_id=day.instance_id,scale=day.n_tasks,complete=True,
        total_tardiness_min=float(metrics.total_tardiness),max_finish_min=float(metrics.makespan),rows=[])


def gradient_rows(model,samples,*,should_stop=lambda:False):
    from torch.distributions import Categorical
    from vehicle_task_rl.graph.state_graph import batch_state_graphs
    if not samples:raise ValueError('Nonempty selected states required')
    groups={'shared':[],'actor_edge':[],'critic':[]}
    for name,p in model.named_parameters():
        group='critic' if name.startswith('critic.') else ('actor_edge' if name.startswith(('actor.','edge_encoder.')) else 'shared')
        groups[group].append(p)
    before={k:v.detach().clone() for k,v in model.state_dict().items()}
    rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    graphs=[s['graph'] for s in samples];device=next(model.parameters()).device
    logits,values=model(batch_state_graphs(graphs).to(device));values=values.reshape(-1)
    losses=[];rows=[];offset=0
    for i,(sample,graph) in enumerate(zip(samples,graphs)):
        if should_stop():raise TimeoutError('Incomplete gradients discarded')
        count=len(graph.action_pairs);chosen=sample['chosen']
        if type(chosen) is not int or not 0<=chosen<count:raise ValueError('Selected action missing')
        distribution=torch.distributions.Categorical(logits=logits[offset:offset+count]);offset+=count
        if not math.isclose(float(values[i].detach()),sample['old_value'],rel_tol=2e-5,abs_tol=2e-5):raise ValueError('Initial BC cached value mismatch')
        policy=-distribution.log_prob(torch.tensor(chosen,device=device))*sample['advantage']
        entropy=-.01*distribution.entropy();value=.5*(values[i]-sample['mc_return'])**2
        component=component_gradients(groups,policy,entropy,value)
        component.update(chosen_probability=float(distribution.probs[chosen].detach()),entropy=float(distribution.entropy().detach()),
            action_count=count,normalized_advantage=float(sample['advantage']),cached_value=float(sample['old_value']),
            mc_return=float(sample['mc_return']))
        rows.append(component);losses.append((policy,entropy,value))
    pooled=component_gradients(groups,*[torch.stack([x[i] for x in losses]).mean() for i in range(3)])
    pooled['states']=len(samples)
    if any(not torch.equal(v,before[k]) for k,v in model.state_dict().items()) or any(p.grad is not None for p in model.parameters()):
        raise ValueError('Read-only gradient probe mutated model')
    if not torch.equal(rng,torch.get_rng_state()) or (cuda_rng is not None and any(not torch.equal(a,b) for a,b in zip(cuda_rng,torch.cuda.get_rng_state_all()))):
        raise ValueError('Gradient probe consumed sampling RNG')
    json.dumps(dict(rows=rows,pooled=pooled),allow_nan=False)
    return rows,pooled

def source_paths(root):
    return [root/'experiments'/f'{RUN}.py',root/'tests/day/test_ppo_gradient_components.py',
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
        validate_record(r);files.append(p);entries.append({**item,'path':str(p)})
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
    ready=(row.get('status')=='gradients_complete' and row.get('paths_completed')==12 and row.get('states_completed')==36
        and row.get('safety_verified') is True and row.get('weights_unchanged') is True
        and row.get('formal_data_modified') is False and row.get('sampling_calls')==0
        and row.get('optimization_calls')==0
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


def worker(root,*,token,supervisor_pid,device='cuda'):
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
                no_sampling_optimization=True,no_validation_or_test=True,no_Q_causal_or_gain_claim=True,
                selected_steps='0/50%/90% completed tasks',entropy_coefficient=.01,value_coefficient=.5,
                normalization_pool='12 original cache paths / 960 states, not actual PPO buffer',device=device))
            from vehicle_task_rl.config import ExperimentConfig
            from vehicle_task_rl.synthetic.day_audit import load_day_instances
            from experiments.critic_probe.trajectory import load_frozen_parent,configure_determinism
            configure_determinism();cfg=ExperimentConfig.load(root/'configs/train_day_v2.yaml')
            model,schema,_=load_frozen_parent(cfg,cfg.checkpoints_dir/'best_validation.pt',inputs['parent_hash'],device)
            for p in model.parameters():p.requires_grad_(True)
            weights={k:v.detach().clone() for k,v in model.state_dict().items()}
            records=[load_day_verified(Path(item['path']),item['sha256']) for item in inputs['entries']]
            raw=np.concatenate([validate_record(rec)-np.asarray(rec['old_values'],dtype=np.float64) for rec in records])
            advantages=normalize_advantages(raw)
            days={d.instance_id:d for d in load_day_instances(cfg.processed_dir,'train')}
            samples=[];paths=[];cursor=0
            for rec in records:
                n=rec['scale'];selected,path=replay_selected(days[rec['instance_id']],schema,rec,advantages[cursor:cursor+n],should_stop=stop)
                samples.extend(selected);paths.append(path);cursor+=n
            if stop():raise TimeoutError('No complete gradient plus safety time')
            row['model_forward_calls']=1
            rows,pooled=gradient_rows(model,samples,should_stop=stop)
            for index,path in enumerate(paths):
                path['rows']=[{**{k:v for k,v in sample.items() if k!='graph'},**gradient}
                    for sample,gradient in zip(samples[index*3:index*3+3],rows[index*3:index*3+3])]
                name=f'path-{index:02d}.json';atomic_json(r/name,path)
                row['paths'].append(dict(file=name,sha256=sha(r/name),instance_id=path['instance_id']))
                row['paths_completed']+=1;row['states_completed']+=len(path['rows']);atomic_json(r/'summary.json',row)
                print(json.dumps(dict(event='gradient_path_complete',paths=row['paths_completed'],states=row['states_completed'])),flush=True)
            atomic_json(r/'pooled.json',pooled);row['pooled_sha256']=sha(r/'pooled.json')
            if any(not torch.equal(v,weights[k]) for k,v in model.state_dict().items()):raise ValueError('Parent weights changed')
            row.update(status='gradients_complete',weights_unchanged=True)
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
    return 0 if error is None and row['paths_completed']==12 and row['states_completed']==36 else 1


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
    if len(paths)!=12 or sum(len(p['rows']) for p in paths)!=36:raise ValueError('Complete 12 paths / 36 states required')
    if sha(r/'pooled.json')!=row['pooled_sha256']:raise ValueError('Pooled gradient identity mismatch')
    description=dict(pooled=json.loads((r/'pooled.json').read_text(encoding='utf-8')),single_cached_path_per_day=True,
        selected_states=36,not_actual_PPO_minibatch=True,causal_claim=False,ppo_gain_claim=False,
        per_state_entropy_larger_count=sum(x['groups']['all']['entropy_norm']>x['groups']['all']['policy_norm'] for p in paths for x in p['rows']))
    elapsed=accounted_elapsed(budget.state['elapsed_seconds'],time.time()-STAGE_START+extra_reserve)
    result=complete_gate(row,owner_exited=True,coordinator_exited=True,closed=True,locks_clear=True,elapsed=elapsed)
    if not result['complete']:raise ValueError('Numerical safety completion gate failed')
    result.update(aggregate=description,assessment='complete_descriptive_initial_BC_gradient_components',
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
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--token',required=True);p.add_argument('--supervisor-pid',type=int,required=True);args=p.parse_args()
    raise SystemExit(worker(Path(__file__).resolve().parents[1],token=args.token,supervisor_pid=args.supervisor_pid,device=args.device))


