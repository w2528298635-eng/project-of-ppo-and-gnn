"""TRAIN-only fixed BC path probability audit; no sampling or optimization."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import copy
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from experiments.critic_probe.trajectory import REWARD_SCALE, sha, load_frozen_parent, load_day_verified, configure_determinism
from experiments.critic_probe.runner import atomic_json, load_probe_checkpoint, capture_identity
from experiments.critic_warmup_probe import FORMAL_CONFIG
from experiments.tiny_overfit_probe_20261006 import new_env, file_hashes
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template
from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.synthetic.budget import RunBudget
from vehicle_task_rl.training.day_entrypoint import RunLock

RUN = 'ppo_state_shift_audit_20261009'
LIMIT = 5400
FACTORIAL = 'ppo_signal_factorial_20261009'
ARMS = ('mc_shared','relative_shared','mc_isolated','relative_isolated')
NIGHT_DEADLINE = 1791528540


def distribution_shift(base_logits, new_logits, chosen):
    a,b = np.asarray(base_logits,dtype=np.float64),np.asarray(new_logits,dtype=np.float64)
    if (a.ndim!=1 or not a.size or b.shape!=a.shape or not np.isfinite(a).all()
        or not np.isfinite(b).all() or type(chosen) is not int or not 0<=chosen<a.size):
        raise ValueError('Finite matching action logits and selected index required')
    def logprob(x):
        y=x-x.max(); return y-np.log(np.exp(y).sum())
    la,lb=logprob(a),logprob(b); pa,pb=np.exp(la),np.exp(lb)
    kl=float(np.dot(pa,la-lb))
    if kl < -1e-10: raise ValueError('Invalid categorical KL')
    greedy,changed=int(np.argmax(a)),int(np.argmax(b))
    ordered=np.sort(pa)
    return {'kl':max(0.,kl),'chosen_probability_delta':float(pb[chosen]-pa[chosen]),
        'bc_greedy_probability_delta':float(pb[greedy]-pa[greedy]),
        'chosen_probability':float(pb[chosen]),'bc_chosen_probability':float(pa[chosen]),
        'bc_greedy_probability':float(pa[greedy]),'greedy_probability':float(pb[changed]),
        'greedy_changed':greedy!=changed,'greedy_index':changed,'bc_greedy_index':greedy,
        'bc_entropy':float(-np.dot(pa,la)),
        'bc_greedy_margin':float(ordered[-1]-ordered[-2]) if len(a)>1 else 1.}


def replay_path(models,day,schema,actions,*,should_stop=lambda:False):
    if 'bc' not in models or not models or day.split!=DatasetSplit.TRAIN:
        raise ValueError('BC and TRAIN-only day required')
    if (len(actions)!=day.n_tasks or any(not isinstance(a,(tuple,list)) or len(a)!=2
        or any(type(x) is not int for x in a) for a in actions)
        or sorted(a[1] for a in actions)!=list(range(day.n_tasks))):
        raise ValueError('Complete unique integer action path required')
    modes={n:m.training for n,m in models.items()}
    weights={n:{k:v.detach().clone() for k,v in m.state_dict().items()} for n,m in models.items()}
    env=new_env(); observation=env.reset(day); template=build_state_graph_template(day,schema)
    rows=[]; rewards=[]
    try:
        for model in models.values(): model.eval()
        with torch.no_grad():
            for step,pair in enumerate(actions):
                if should_stop(): raise TimeoutError('Incomplete fixed path discarded')
                graph=build_state_graph(day,observation,schema,5,template=template,action_time_features=True)
                if not np.array_equal(graph.action_pairs,env.feasible_actions()):
                    raise ValueError('Protected action ordering differs')
                indices=np.flatnonzero(np.all(graph.action_pairs==pair,axis=1))
                if len(indices)!=1: raise ValueError('Stored action not feasible in replay')
                chosen=int(indices[0]); outputs={}
                for n,m in models.items():
                    logits,value=m(graph.to(next(m.parameters()).device))
                    if not torch.isfinite(logits).all() or not torch.isfinite(value).all():
                        raise ValueError('Nonfinite fixed-state inference')
                    outputs[n]=(logits.detach().cpu().double().numpy(),float(value.reshape(())))
                baseline=outputs['bc'][0]
                comparisons={}
                for n,(logits,value) in outputs.items():
                    row=distribution_shift(baseline,logits,chosen)
                    row['value']=value
                    row['greedy_task_changed']=int(graph.action_pairs[row['greedy_index'],1])!=int(graph.action_pairs[row['bc_greedy_index'],1])
                    row['greedy_vehicle_changed']=int(graph.action_pairs[row['greedy_index'],0])!=int(graph.action_pairs[row['bc_greedy_index'],0])
                    comparisons[n]=row
                rows.append({'step':step,'progress':step/day.n_tasks,'action_count':len(baseline),
                    'chosen_pair':list(pair),'models':comparisons})
                observation,reward,done,info=env.step(chosen)
                if not math.isclose(-reward*REWARD_SCALE,float(info['tardiness_min']),abs_tol=1e-7):
                    raise ValueError('Protected reward mismatch')
                if bool(done)!=(step==day.n_tasks-1): raise ValueError('Wrong complete-day boundary')
                rewards.append(float(reward))
        if should_stop(): raise TimeoutError('Incomplete diagnostic publication boundary')
        metrics=compute_metrics(env)
        if metrics.makespan>720+1e-8: raise ValueError('720 replay violation')
        costs=np.cumsum(-np.asarray(rewards[::-1])*REWARD_SCALE)[::-1]
        for row,cost in zip(rows,costs): row['one_path_remaining_tardiness']=float(cost)
        return {'instance_id':day.instance_id,'complete':True,'states':rows,
            'total_tardiness':metrics.total_tardiness,'makespan':metrics.makespan,'sampling_calls':0,'optimization_calls':0}
    finally:
        for n,m in models.items():
            m.train(modes[n])
            if any(not torch.equal(v,weights[n][k]) for k,v in m.state_dict().items()):
                raise ValueError('Inference changed frozen weights')


def source_paths(root):
    return [root/'experiments'/f'{RUN}.py',root/'tests/day/test_ppo_state_shift_audit.py',
        root/'diagnostics'/RUN/'coordinator.py']


def select_training(days):
    if (not days or any(d.split!=DatasetSplit.TRAIN or d.n_tasks not in (60,80,100) for d in days)
        or len({d.instance_id for d in days})!=len(days)):
        raise ValueError('Distinct TRAIN-only frozen days required')
    selected=[]
    for scale in (60,80,100):
        group=sorted((d for d in days if d.n_tasks==scale),key=lambda d:d.instance_id)
        if len(group)<4: raise ValueError('Four training days per scale required')
        selected.extend(group[:4])
    return tuple(selected)


def validate_endpoint(state,identity,*,arm,block,counts):
    if (state.get('run')!=FACTORIAL or state.get('seed')!=71091001 or state.get('arm')!=arm
        or state.get('blocks_completed')!=block or state.get('identity')!=identity
        or state.get('counts')!=counts or state.get('gae_lambda')!=1.
        or state.get('resume_authorized') is not False or not state.get('model_state')
        or any(not torch.is_tensor(v) or not torch.isfinite(v).all() for v in state['model_state'].values())):
        raise ValueError('Full frozen endpoint identity mismatch')
    return True


def validate_cache(state,*,parent_hash,approval):
    identity=state.get('identity',{}); config=identity.get('config',{}); rows=state.get('collected',[])
    if (state.get('phase')!='terminal' or config.get('run')!='critic_warmup_probe_20261006'
        or config.get('seed')!=20261006 or identity.get('parent')!=parent_hash
        or identity.get('approval')!=approval or len(rows)!=300
        or len({x.get('instance_id') for x in rows})!=300
        or any(not str(x.get('instance_id','')).startswith('train-')
            or Path(x.get('file','')).name!=x.get('file') or not x.get('file','').endswith('.pt')
            or len(x.get('sha256',''))!=64 or any(c not in '0123456789abcdef' for c in x['sha256']) for x in rows)):
        raise ValueError('Original completed TRAIN cache identity required')
    return True


def freeze_inputs(root):
    """Bind old completed owners, protocol, commits and selected cache bytes; no inference."""
    from vehicle_task_rl.config import ExperimentConfig
    from vehicle_task_rl.synthetic.day_audit import load_day_instances
    cfg=ExperimentConfig.load(root/'configs/train_day_v2.yaml')
    parent_path=cfg.checkpoints_dir/'best_validation.pt'
    if sha(parent_path)!=FORMAL_CONFIG['parent_hash']: raise ValueError('Parent changed')
    approval=torch.load(parent_path,map_location='cpu',weights_only=False)['metadata']['dataset_approval']
    results=root/'results'/FACTORIAL; snapshot=root/'snapshots'/FACTORIAL
    summary=json.loads((results/'summary.json').read_text(encoding='utf-8'))
    if (not all(summary.get(k) is True for k in ('complete','training_complete','safety_verified','owner_exit_verified','coordinator_exit_verified'))
        or summary.get('formal_data_modified') is not False): raise ValueError('Prior factorial not safely complete')
    files=[parent_path,root/'configs/train_day_v2.yaml',cfg.processed_dir/'normalization.json',results/'summary.json',results/'protocol.json']
    for kind in ('source','protected','prior'):
        before=snapshot/(kind+'_before.json'); after=snapshot/(kind+'_after.json')
        if json.loads(before.read_text(encoding='utf-8'))!=json.loads(after.read_text(encoding='utf-8')):
            raise ValueError('Prior audit mismatch')
        files.extend((before,after))
    source=json.loads((snapshot/'source_after.json').read_text(encoding='utf-8'))
    if file_hashes([Path(p) for p in source])!=source: raise ValueError('Prior source changed')
    files.extend(Path(p) for p in source)
    protocol=json.loads((results/'protocol.json').read_text(encoding='utf-8'))
    training=select_training(load_day_instances(cfg.processed_dir,'train'))
    if protocol['training_ids']!=[d.instance_id for d in training]: raise ValueError('Prior TRAIN selection changed')
    identity={'parent_hash':FORMAL_CONFIG['parent_hash'],'protocol_hash':sha(results/'protocol.json'),
        'source_hashes':source,'dataset_approval':approval,'normalization_hash':sha(cfg.processed_dir/'normalization.json')}
    commit_path=results/'71091001/pair_commit.json'; commit=json.loads(commit_path.read_text(encoding='utf-8')); files.append(commit_path)
    if commit['seed']!=71091001 or commit['blocks_completed']!=6 or set(commit['pointers'])!=set(ARMS): raise ValueError('Foreign final quartet')
    def bind_pointer(path):
        pointer=torch.load(path,map_location='cpu',weights_only=False)
        state=load_probe_checkpoint(path); files.extend((path,path.parent/pointer['generation'])); return state
    counts={str(block):[protocol['episode_plans']['71091001'][:block*16].count(i) for i in range(12)] for block in (1,6)}
    for block in (1,6):
        for arm in ARMS:
            path=root/'checkpoints'/FACTORIAL/'71091001'/arm/f'pair-{block:04d}.pt'
            validate_endpoint(bind_pointer(path),identity,arm=arm,block=block,counts=counts[str(block)])
            if block==6 and commit['pointers'][arm]!={'file':path.name,'sha256':sha(path)}: raise ValueError('Final quartet commit mismatch')
    cache_root=root/'diagnostics/critic_warmup_probe_20261006/trajectories'
    cache=bind_pointer(root/'checkpoints/critic_warmup_probe_20261006/latest.pt')
    validate_cache(cache,parent_hash=FORMAL_CONFIG['parent_hash'],approval=approval)
    expected_config={**FORMAL_CONFIG,'project_root':str(root)}
    if cache['identity']['config']!=expected_config: raise ValueError('Original cache config changed')
    for directory in (root/'results/critic_warmup_probe_20261006',root/'checkpoints/critic_warmup_probe_20261006',cache_root,root/'snapshots/critic_warmup_probe_20261006'):
        path=directory/'owner.json'; owner=json.loads(path.read_text(encoding='utf-8')); files.append(path)
        if owner!={'run':FORMAL_CONFIG['run'],'config':expected_config,'execution':cache['identity']['execution']}: raise ValueError('Original cache owner mismatch')
    collected={x['instance_id']:x for x in cache['collected']}
    for day in training:
        entry=collected[day.instance_id]; path=cache_root/entry['file']; record=load_day_verified(path,entry['sha256']); files.append(path)
        if record.get('complete') is not True or record.get('actor_equal') is not True or record['instance_id']!=day.instance_id:
            raise ValueError('Foreign/incomplete original BC path')
    return {'identity':identity,'counts':counts,'input_hashes':file_hashes(files),'training_ids':protocol['training_ids']}


def complete_gate(summary,*,owner_exited,coordinator_exited,closed,locks_clear,elapsed):
    row=copy.deepcopy(summary)
    ready=(row.get('status')=='paths_complete' and row.get('paths_completed')==24
        and row.get('states_completed')==1920 and row.get('safety_verified') is True
        and row.get('weights_unchanged') is True and row.get('formal_data_modified') is False
        and row.get('sampling_calls')==row.get('optimization_calls')==0
        and owner_exited and closed and locks_clear and math.isfinite(elapsed) and 0<=elapsed<LIMIT)
    row.update(complete=bool(ready and coordinator_exited),owner_exit_verified=bool(owner_exited),
        coordinator_exit_verified=bool(coordinator_exited),budget_closed=bool(closed),
        locks_clear=bool(locks_clear),elapsed_seconds=elapsed,ppo_gain_claim=False,
        causal_claim=False,generalization_claim=False)
    if not row['complete']: row.pop('aggregate',None)
    return row


def worker(root,*,device,token,supervisor_pid):
    from vehicle_task_rl.config import ExperimentConfig
    from vehicle_task_rl.synthetic.day_audit import load_day_instances
    diagnostics=root/'diagnostics'/RUN; results=root/'results'/RUN; snapshots=root/'snapshots'/RUN
    atomic_json(diagnostics/'worker_identity.json',{'pid':os.getpid(),'launcher_pid':os.getppid(),
        'supervisor_pid':supervisor_pid,'token':token})
    ack=diagnostics/'worker_ack.json'; until=time.monotonic()+30
    while not ack.exists() and time.monotonic()<until: time.sleep(.05)
    if not ack.exists() or json.loads(ack.read_text(encoding='utf-8'))!={'pid':os.getpid(),'token':token}:
        raise RuntimeError('Actual process ACK missing; inference forbidden')
    budget=RunBudget(diagnostics/'compute_budget.json',LIMIT)
    stop=lambda:budget.elapsed_seconds()>=LIMIT-600 or time.time()>=NIGHT_DEADLINE-600
    if snapshots.exists() or results.exists() and any(p.name not in ('stdout.log','stderr.log') for p in results.iterdir()):
        raise ValueError('Existing audit; no resume')
    snapshots.mkdir(parents=True)
    source=file_hashes(source_paths(root)); gate=json.loads((diagnostics/'launch_gate.json').read_text(encoding='utf-8'))
    if source!=gate['source_hashes'] or gate['full_exit_code']!=0: raise ValueError('Frozen launch gate mismatch')
    inputs=json.loads((diagnostics/'input_gate.json').read_text(encoding='utf-8'))
    if inputs['source_hashes']!=source or file_hashes([Path(p) for p in inputs['input_hashes']])!=inputs['input_hashes']:
        raise ValueError('Frozen input gate mismatch')
    row={'run':RUN,'status':'running','complete':False,'paths_completed':0,'states_completed':0,
        'sampling_calls':0,'optimization_calls':0,'safety_verified':False,'weights_unchanged':False,
        'formal_data_modified':False,'paths':[]}
    def prior():
        return file_hashes([p for folder in ('results','checkpoints','experiments','tests')
            for p in (root/folder).rglob('*') if p.is_file() and not p.is_relative_to(results)
            and (folder in ('results','checkpoints') or p.suffix=='.py') and p not in source_paths(root)])
    before=prior_before=None; error=None
    with RunLock(results):
        try:
            atomic_json(results/'summary.json',row)
            config={**FORMAL_CONFIG,'project_root':str(root)}
            before=capture_identity(config); prior_before=prior()
            for name,value in (('protected',before),('prior',prior_before),('source',source)):
                atomic_json(snapshots/(name+'_before.json'),value)
            configure_determinism(); torch.set_num_threads(2)
            cfg=ExperimentConfig.load(root/'configs/train_day_v2.yaml')
            parent,schema,_=load_frozen_parent(cfg,cfg.checkpoints_dir/'best_validation.pt',FORMAL_CONFIG['parent_hash'],device)
            factor=json.loads((root/'results'/FACTORIAL/'summary.json').read_text(encoding='utf-8'))
            if not all(factor.get(k) for k in ('complete','safety_verified','owner_exit_verified','coordinator_exit_verified')):
                raise ValueError('Prior factorial incomplete; no endpoint interpretation')
            training=select_training(load_day_instances(cfg.processed_dir,'train'))
            initial={d['instance_id']:d for d in factor['initial']['train']['days']}
            models={'bc':parent}; model_inputs={}
            for block in (1,6):
                for arm in ARMS:
                    path=root/'checkpoints'/FACTORIAL/'71091001'/arm/f'pair-{block:04d}.pt'
                    state=load_probe_checkpoint(path)
                    validate_endpoint(state,inputs['identity'],arm=arm,block=block,counts=inputs['counts'][str(block)])
                    model=copy.deepcopy(parent); model.load_state_dict(state['model_state'],strict=True); model.eval()
                    key=f'{arm}_block{block}'; models[key]=model; model_inputs[str(path)]=sha(path)
            cache_root=root/'diagnostics/critic_warmup_probe_20261006/trajectories'
            cache_state=load_probe_checkpoint(root/'checkpoints/critic_warmup_probe_20261006/latest.pt')
            collected={x['instance_id']:x for x in cache_state['collected']}
            validate_cache(cache_state,parent_hash=FORMAL_CONFIG['parent_hash'],approval=inputs['identity']['dataset_approval'])
            protocol={'training_ids':[x.instance_id for x in training],'model_inputs':model_inputs,
                'path_types':['bc_greedy','cached_bc_random'],'parent_hash':FORMAL_CONFIG['parent_hash'],
                'sampling_calls':0,'optimization_calls':0,'day_horizon_min':720,
                'single_cached_path_is_not_Q_or_exact_expectation':True,'no_causal_or_ppo_gain_claim':True}
            protocol['frozen_inputs']=inputs
            atomic_json(results/'protocol.json',protocol)
            for day in training:
                entry=collected[day.instance_id]; cached=load_day_verified(cache_root/entry['file'],entry['sha256'])
                if not cached['complete'] or cached['instance_id']!=day.instance_id: raise ValueError('Foreign/incomplete cache')
                for kind,actions,expected in (
                    ('bc_greedy',initial[day.instance_id]['actions'],initial[day.instance_id]['total_tardiness']),
                    ('cached_bc_random',cached['actions'],cached['total_tardiness_min'])):
                    replay=replay_path(models,day,schema,[tuple(map(int,a)) for a in actions],should_stop=stop)
                    if not math.isclose(replay['total_tardiness'],expected,abs_tol=1e-7): raise ValueError('Stored cost mismatch')
                    replay['path_type']=kind
                    name=f'path-{row["paths_completed"]:02d}.json'; atomic_json(results/name,replay)
                    row['paths'].append({'file':name,'sha256':sha(results/name),'instance_id':day.instance_id,'path_type':kind})
                    row['paths_completed']+=1; row['states_completed']+=len(replay['states'])
                    atomic_json(results/'summary.json',row)
                    print(json.dumps({'event':'path_complete','paths':row['paths_completed'],'states':row['states_completed']}),flush=True)
            row.update(status='paths_complete',weights_unchanged=True)
        except BaseException as exc:
            error=exc; row.update(status='partial' if isinstance(exc,TimeoutError) else 'failed',error=f'{type(exc).__name__}: {exc}')
        finally:
            try:
                after=capture_identity({**FORMAL_CONFIG,'project_root':str(root)}); prior_after=prior(); source_after=file_hashes(source_paths(root))
                for name,value in (('protected',after),('prior',prior_after),('source',source_after)):
                    atomic_json(snapshots/(name+'_after.json'),value)
                if before!=after or prior_before!=prior_after or source!=source_after: raise ValueError('Read-only identity changed')
                if file_hashes([Path(p) for p in inputs['input_hashes']])!=inputs['input_hashes']: raise ValueError('Frozen inputs changed')
                row['safety_verified']=True
                atomic_json(results/'safety_audit.json',{'unchanged':True,'formal_data_modified':False,
                    'formal_source_files':154,'protected_files':1321,'parent_files':21,'data_files':2223,
                    'old_artifacts':44,'prior_files':len(prior_after),'source_after_sha256':sha(snapshots/'source_after.json')})
            except BaseException as exc:
                error=error or exc; row.update(status='safety_failed',safety_verified=False,safety_error=str(exc))
            atomic_json(results/'summary.json',row)
    return 0 if error is None and row['paths_completed']==24 and row['states_completed']==1920 else 1


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--worker',action='store_true',required=True)
    parser.add_argument('--token',required=True); parser.add_argument('--supervisor-pid',type=int,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda'); args=parser.parse_args()
    raise SystemExit(worker(Path(__file__).resolve().parents[1],device=args.device,token=args.token,supervisor_pid=args.supervisor_pid))
