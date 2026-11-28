"""Fresh independent complete panels and finite atomic report consumption."""
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import numpy as np
import torch
from vehicle_task_rl.algorithms.ppo import PPO,RolloutBuffer
from vehicle_task_rl.domain import DatasetSplit
from experiments.tiny_overfit_probe_20261006 import rollout
from experiments.critic_probe.runner import atomic_json,save_probe_checkpoint,load_probe_checkpoint
from experiments.critic_probe.trajectory import sha
from .contract import panel_plan,summarize_advantages,SEED,EXPECTED_STATES
from .trace import trace_update,white_advantages

def json_native(value):
    if isinstance(value,np.generic):return json_native(value.item())
    if value is None or isinstance(value,(str,bool,int)):return value
    if isinstance(value,float):
        if not math.isfinite(value):raise FloatingPointError('Nonfinite report scalar')
        return value
    if isinstance(value,dict):return {str(k):json_native(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_native(v) for v in value]
    raise ValueError(f'Unsupported report type: {type(value).__name__}')

def panel_payload_sha256(report):
    core={k:v for k,v in report.items() if k!='final'}
    return hashlib.sha256(json.dumps(json_native(core),sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def fresh_policy(parent,schema,stop):
    model=copy.deepcopy(parent)
    for p in model.parameters():p.requires_grad_(True);p.grad=None
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-5)
    return PPO(model,optimizer,schema,top_k=5,clip_ratio=.2,entropy_coefficient=.01,value_coefficient=.5,
               max_grad_norm=.5,epochs=4,minibatch_size=32,action_time_features=True,target_kl=.02,
               full_buffer_diagnostics=True,should_stop=stop)

def buffer_rows(buffer,*,panel,plan,white=None):
    if buffer.advantages is None or buffer.returns is None:raise ValueError('Finished buffer required')
    if white is None:white=white_advantages(buffer,'cpu').tolist()
    rows=[];cursor=0
    for trajectory,day in enumerate(plan):
        if cursor>=len(buffer):raise ValueError('Incomplete path')
        n=buffer.entries[cursor].instance.n_tasks
        for step in range(n):
            if cursor>=len(buffer):raise ValueError('Incomplete path')
            e=buffer.entries[cursor]
            if (e.instance.split!=DatasetSplit.TRAIN or e.instance.instance_id!=day or
                e.instance.n_tasks!=n or e.done!=(step==n-1) or
                n-int(np.count_nonzero(e.observation.remaining_mask))!=step):raise ValueError('Complete TRAIN path boundary required')
            if e.graph is None:raise ValueError('Original action graph required')
            identity=hashlib.sha256(np.asarray(e.graph.action_pairs,dtype=np.int64).tobytes()).hexdigest()
            rows.append(dict(index=cursor,panel=panel,day=day,trajectory=trajectory,step=step,scale=n,
                progress_quartile=step*4//n,reward=e.reward,mc=float(buffer.returns[cursor]),old_value=e.old_value,
                raw_advantage=float(buffer.advantages[cursor]),white_advantage=float(white[cursor]),done=bool(e.done),
                action=e.action_pair,mask_sha256=identity))
            cursor+=1
    if cursor!=len(buffer) or len(white)!=len(buffer):raise ValueError('Unexpected trailing states')
    json_native(rows)
    return rows

def validate_panel(report):
    r=json_native(report);panel=r.get('panel')
    if type(panel) is not int or panel not in range(3):raise ValueError('Unknown panel')
    n=EXPECTED_STATES[panel]
    if r.get('complete') is not True or r.get('paths_completed')!=16 or r.get('states_completed')!=n:
        raise ValueError('Only a complete panel may commit')
    rows=r['rows'];changes=r['trace']['distribution_changes'];final=r['final']
    if len(rows)!=n or len(changes)!=n or final['tensor_count']!=66 or final['finite'] is not True:
        raise ValueError('Panel row/distribution/weights incomplete')
    for key in ('pointer_sha256','generation_sha256'):
        if len(final[key])!=64 or any(x not in '0123456789abcdef' for x in final[key]):raise ValueError('Bad checkpoint identity')
    counts={};offset=0;scales=[]
    for trajectory in range(16):
        path=[x for x in rows if x['trajectory']==trajectory]
        if not path:raise ValueError('Missing trajectory')
        size=path[0]['scale'];day=path[0]['day']
        if size not in (60,80,100) or len(path)!=size:raise ValueError('Wrong scale/path length')
        if any(x['day']!=day or x['scale']!=size or x['step']!=i or x['index']!=offset+i or
               bool(x['done'])!=(i==size-1) for i,x in enumerate(path)):raise ValueError('Bad ordered complete day')
        counts[day]=counts.get(day,0)+1;offset+=size;scales.append(size)
    if len(counts)!=4 or set(counts.values())!={4}:raise ValueError('Four days each four paths required')
    expected=([60]*8+[80]*4+[100]*4,[60]*4+[80]*8+[100]*4,[60]*4+[80]*4+[100]*8)[panel]
    if scales!=expected or [x['index'] for x in changes]!=list(range(n)):raise ValueError('Frozen panel layout mismatch')
    for x,z in zip(rows,changes):
        if (z.get('day')!=x['day'] or z.get('progress_quartile')!=x['step']*4//x['scale'] or
            z.get('action_support_sha256')!=x['mask_sha256']):raise ValueError('Distribution/state support metadata mismatch')
        if not 0<=z['initial_action_probability']<=1 or not 0<=z['final_action_probability']<=1:
            raise ValueError('Invalid sampled action probability')
    return None

def write_panel(path,report):
    path=Path(path)
    if path.exists():raise FileExistsError('Panel already committed; no resume/retry')
    native=json_native(report);validate_panel(native);atomic_json(path,native)
    validate_panel(json.loads(path.read_text(encoding='utf-8')))

def run_panel(parent,days,schema,*,panel_index,stop,checkpoint_dir):
    plans=panel_plan(days);plan=plans[panel_index];byid={d.instance_id:d for d in days}
    p=fresh_policy(parent,schema,stop);p.model.eval();buffer=RolloutBuffer();paths=[]
    for i,day in enumerate(plan):
        if stop():raise TimeoutError('Panel collection deadline')
        seed=SEED+100000+1000*panel_index+i
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        paths.append(rollout(p.model,byid[day],schema,deterministic=False,buffer=buffer,should_stop=stop))
    buffer.finish(1.,1.)
    if len(buffer)!=EXPECTED_STATES[panel_index]:raise ValueError('Wrong complete buffer size')
    seed=SEED+1000000+panel_index;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    p.model.train();trace=trace_update(p,buffer,panel=panel_index,stop=stop)
    if stop():raise TimeoutError('Panel incomplete at deadline; no commit')
    rows=buffer_rows(buffer,panel=panel_index,plan=plan,white=trace.pop('white_advantages'))
    state={k:v.detach().cpu().clone() for k,v in p.model.state_dict().items()}
    if len(state)!=66 or any(not torch.isfinite(t).all() for t in state.values()):raise ValueError('Final finite66 required')
    path=Path(checkpoint_dir)/f'panel-{panel_index}.pt'
    if path.exists():raise FileExistsError('No checkpoint overwrite')
    report=dict(panel=panel_index,complete=True,paths_completed=16,states_completed=len(buffer),rows=rows,paths=paths,
                advantages=summarize_advantages(rows),trace=trace,initial_same_bc=True,fresh_adam=True)
    pointer_sha=save_probe_checkpoint(path,dict(panel=panel_index,model_state=state,optimizer_state=p.optimizer.state_dict(),resume_authorized=False,
                     panel_payload_sha256=panel_payload_sha256(report)))
    saved=load_probe_checkpoint(path)
    if any(not torch.equal(state[k],saved['model_state'][k]) for k in state):raise ValueError('Committed final differs from observed model')
    pointer=torch.load(path,map_location='cpu',weights_only=False)
    report['final']=dict(path=str(path),tensor_count=66,finite=True,pointer_sha256=pointer_sha,generation_sha256=pointer['sha256'])
    validate_panel(report);return json_native(report)
