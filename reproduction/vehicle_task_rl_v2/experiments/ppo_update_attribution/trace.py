"""Read-only attribution around an explicit original PPO update."""
import hashlib
import random
from contextlib import contextmanager
import numpy as np
import torch
from torch.distributions import Categorical
from vehicle_task_rl.algorithms.ppo import clipped_policy_objective
from vehicle_task_rl.graph.state_graph import batch_state_graphs,build_state_graph

def rng_snapshot():
    n=np.random.get_state()
    return dict(python=random.getstate(),numpy=(n[0],torch.from_numpy(n[1].copy()),*n[2:]),
                cpu=torch.random.get_rng_state().clone(),
                cuda=[s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [])

def restore_rng(s):
    random.setstate(s['python']);n=s['numpy'];np.random.set_state((n[0],n[1].numpy(),*n[2:]))
    torch.random.set_rng_state(s['cpu'])
    if s['cuda']:torch.cuda.set_rng_state_all(s['cuda'])

@contextmanager
def readonly(model):
    rng=rng_snapshot();modes=[(m,m.training) for m in model.modules()]
    try:yield
    finally:
        restore_rng(rng)
        for m,mode in modes:m.training=mode

def categorical_kl(old_probs,new_probs,mask_identity):
    if mask_identity[0]!=mask_identity[1] or old_probs.shape!=new_probs.shape or old_probs.ndim!=1:
        raise ValueError('Categorical support/order mismatch')
    a,b=old_probs.double(),new_probs.double()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise FloatingPointError('Nonfinite probabilities')
    if (a<0).any() or (b<0).any() or not torch.isclose(a.sum(),a.new_tensor(1.),atol=2e-6) or not torch.isclose(b.sum(),b.new_tensor(1.),atol=2e-6):
        raise ValueError('Invalid categorical probabilities')
    positive=a>0
    value=(a[positive]*(a[positive].log()-b[positive].log())).sum()
    if not torch.isfinite(value):raise FloatingPointError('Nonfinite categorical KL')
    return float(value)

def graph_for(p,e):
    return e.graph if e.graph is not None else build_state_graph(e.instance,e.observation,p.feature_schema,
                           top_k=p.top_k,action_time_features=p.action_time_features)

def batch_forward(p,b,indices):
    device=next(p.model.parameters()).device
    graphs=[graph_for(p,b.entries[int(i)]) for i in indices]
    logits,values=p.model(batch_state_graphs(graphs).to(device));offset=0;logs=[];entropy=[];probs=[]
    for i,g in zip(indices,graphs):
        matches=np.flatnonzero(np.all(g.action_pairs==b.entries[int(i)].action_pair,axis=1))
        if len(matches)!=1:raise RuntimeError('Stored action does not match graph edges')
        count=g.candidate_index.shape[1];dist=Categorical(logits=logits[offset:offset+count]);offset+=count
        logs.append(dist.log_prob(torch.tensor(int(matches[0]),device=device)));entropy.append(dist.entropy())
        probs.append(dist.probs)
    return torch.stack(logs),torch.stack(entropy).mean(),values.reshape(-1),graphs,probs

def white_advantages(b,device):
    a=torch.as_tensor(b.advantages,dtype=torch.float32,device=device)
    return (a-a.mean())/a.std(unbiased=False).clamp_min(1e-8)

def grad_vector(loss,params,*,retain=False):
    grads=torch.autograd.grad(loss,params,retain_graph=retain,allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g.detach()).reshape(-1) for p,g in zip(params,grads)])

def vector_report(vectors):
    norms={k:float(v.double().norm()) for k,v in vectors.items()};angles={}
    for a in vectors:
        for b in vectors:
            if a<b:angles[a+'__'+b]=float(torch.dot(vectors[a].double(),vectors[b].double()))/(norms[a]*norms[b]) if norms[a]*norms[b] else None
    if not all(np.isfinite(v) for v in norms.values()):raise FloatingPointError('Nonfinite component gradient')
    return dict(norms=norms,cosines=angles)

def component_report(p,policy,entropy,value):
    named=[(n,x) for n,x in p.model.named_parameters() if x.requires_grad];params=[x for _,x in named]
    losses=dict(policy=policy,entropy=-p.entropy_coefficient*entropy,value=p.value_coefficient*value)
    vectors={k:grad_vector(loss,params,retain=True) for k,loss in losses.items()}
    mask=torch.cat([torch.full((x.numel(),),not n.startswith(('actor.','edge_encoder.','critic.')),device=x.device,dtype=torch.bool) for n,x in named])
    return dict(all=vector_report(vectors),shared=vector_report({k:v[mask] for k,v in vectors.items()}))

def day_gradient_report(p,b,*,stop):
    device=next(p.model.parameters()).device;a=white_advantages(b,device)
    params=[x for x in p.model.parameters() if x.requires_grad]
    named=[(n,x) for n,x in p.model.named_parameters() if x.requires_grad]
    mask=torch.cat([torch.full((x.numel(),),not n.startswith(('actor.','edge_encoder.','critic.')),dtype=torch.bool) for n,x in named])
    daily={};total=torch.zeros(sum(x.numel() for x in params),dtype=torch.float64)
    with readonly(p.model):
        for day in sorted({e.instance.instance_id for e in b.entries}):
            indices=[i for i,e in enumerate(b.entries) if e.instance.instance_id==day]
            v=torch.zeros_like(total)
            for start in range(0,len(indices),p.minibatch_size):
                if stop():raise TimeoutError('Day gradient deadline')
                ids=indices[start:start+p.minibatch_size]
                logs,_,_,_,_=batch_forward(p,b,ids)
                loss=-(logs*a[ids]).sum()/len(b)
                v+=grad_vector(loss,params).double().cpu()
            daily[day]=v;total+=v
        independent=torch.zeros_like(total)
        for start in range(0,len(b),p.minibatch_size):
            if stop():raise TimeoutError('Full gradient deadline')
            ids=list(range(start,min(len(b),start+p.minibatch_size)))
            logs,_,_,_,_=batch_forward(p,b,ids)
            independent+=grad_vector(-(logs*a[ids]).sum()/len(b),params).double().cpu()
    if not torch.isfinite(total).all() or not torch.isfinite(independent).all():raise FloatingPointError('Nonfinite day gradient')
    def part(m):
        vs={k:v[m] for k,v in daily.items()};v=total[m];norm=float(v.norm());normsum=sum(float(x.norm()) for x in vs.values())
        projections={k:float(torch.dot(x,v))/(norm*norm) if norm else None for k,x in vs.items()}
        absmass=sum(abs(x) for x in projections.values() if x is not None)
        return dict(total_norm=norm,weighted_day_norm_sum=normsum,cancellation_ratio=norm/normsum if normsum else None,
                    sum_error_norm=float((v-independent[m]).norm()),
                    max_abs_projection_share=max((abs(x)/absmass for x in projections.values() if x is not None),default=None) if absmass else None,
                    day_cosines=vector_report(vs)['cosines']),projections
    allr,allproj=part(torch.ones_like(mask));shared,sharedproj=part(mask)
    return dict(states=len(b),all=allr,shared=shared,days={k:dict(states=sum(e.instance.instance_id==k for e in b.entries),
                weight=sum(e.instance.instance_id==k for e in b.entries)/len(b),all_norm=float(v.norm()),shared_norm=float(v[mask].norm()),
                all_projection=allproj[k],shared_projection=sharedproj[k]) for k,v in daily.items()})

def distribution_snapshot(p,b,stop):
    result=[]
    with readonly(p.model),torch.no_grad():
        for start in range(0,len(b),p.minibatch_size):
            if stop():raise TimeoutError('Distribution deadline')
            ids=list(range(start,min(start+p.minibatch_size,len(b))))
            _,_,_,graphs,probs=batch_forward(p,b,ids)
            for g,prob,i in zip(graphs,probs,ids):
                identity=hashlib.sha256(np.asarray(g.action_pairs,dtype=np.int64).tobytes()).hexdigest()
                selected=int(np.flatnonzero(np.all(g.action_pairs==b.entries[i].action_pair,axis=1))[0])
                if not torch.isfinite(prob).all():raise FloatingPointError('Nonfinite distribution')
                result.append(dict(identity=identity,probs=prob.detach().cpu(),greedy=tuple(map(int,g.action_pairs[int(prob.argmax())])),selected=selected))
    return result

def distribution_change(p,b,initial,stop):
    final=distribution_snapshot(p,b,stop);rows=[]
    for i,(a,z) in enumerate(zip(initial,final)):
        e=b.entries[i];step=e.instance.n_tasks-int(np.count_nonzero(e.observation.remaining_mask))
        rows.append(dict(index=i,day=e.instance.instance_id,progress_quartile=step*4//e.instance.n_tasks,
                    kl_initial_to_final=categorical_kl(a['probs'],z['probs'],(a['identity'],z['identity'])),
                    task_flip=a['greedy'][1]!=z['greedy'][1],vehicle_flip=a['greedy'][0]!=z['greedy'][0],
                    initial_action_probability=float(a['probs'][a['selected']]),final_action_probability=float(z['probs'][z['selected']]),
                    action_support_sha256=a['identity']))
    return rows

def trace_update(p,b,*,panel,stop):
    if b.advantages is None or b.returns is None or not len(b):raise ValueError('Finished nonempty buffer required')
    if not np.isfinite(b.advantages).all() or not np.isfinite(b.returns).all():raise FloatingPointError('Nonfinite targets')
    initial=distribution_snapshot(p,b,stop);day_grad=day_gradient_report(p,b,stop=stop)
    device=next(p.model.parameters()).device;a=white_advantages(b,device)
    returns=torch.as_tensor(b.returns,dtype=torch.float32,device=device)
    old=torch.tensor([e.old_log_prob for e in b.entries],dtype=torch.float32,device=device)
    totals=dict(policy_loss=0.,value_loss=0.,entropy=0.,grad_norm=0.);batches=0;kl_total=clip_total=0.;diagnostic_batches=0
    early=False;optimized=0;unique=set();epochs_completed=0;trigger_batch=0;diagnostics={};records=[];first=None;trigger=None
    if p.full_buffer_diagnostics:
        before=p._full_kl(b,old,device)
        if before is not None:diagnostics['full_buffer_kl_before']=before
    for epoch in range(p.epochs):
        if p._stopped() or stop():break
        order=torch.randperm(len(b),device=device)
        for start in range(0,len(b),p.minibatch_size):
            if p._stopped() or stop():break
            ids=order[start:start+p.minibatch_size]
            logs,entropy,value,_,_=batch_forward(p,b,ids)
            with torch.no_grad():
                log_ratio=logs-old[ids];ratio=log_ratio.exp()
                kl=float(((ratio-1.)-log_ratio).mean());clip=float(((ratio-1.).abs()>p.clip_ratio).float().mean())
            if not np.isfinite(kl):raise FloatingPointError('Nonfinite PPO KL')
            kl_total+=kl;clip_total+=clip;diagnostic_batches+=1
            row=dict(epoch=epoch,indices=ids.tolist(),sampled_action_kl=kl,clip_fraction=clip,stepped=False,components=None)
            records.append(row)
            rejected=p.target_kl is not None and kl>1.5*p.target_kl
            policy=-clipped_policy_objective(logs,old[ids],a[ids],p.clip_ratio).mean()
            vl=torch.nn.functional.mse_loss(value,returns[ids])
            if rejected:
                with readonly(p.model):row['components']=component_report(p,policy,entropy,vl)
                early=True;trigger_batch=diagnostic_batches;trigger=row;break
            loss=policy+p.value_coefficient*vl-p.entropy_coefficient*entropy
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite PPO loss')
            if p._stopped() or stop():break
            if first is None:
                with readonly(p.model):row['components']=component_report(p,policy,entropy,vl)
            p.optimizer.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(p.model.parameters(),p.max_grad_norm)
            if not torch.isfinite(norm):raise FloatingPointError('Nonfinite PPO gradient')
            if p._stopped() or stop():
                p.optimizer.zero_grad(set_to_none=True);break
            p.optimizer.step();row['stepped']=True
            if first is None:first=row
            optimized+=len(ids);unique.update(int(k) for k in ids.tolist())
            for k,v in zip(totals,(policy,vl,entropy,norm)):totals[k]+=float(v.detach())
            batches+=1
        else:epochs_completed+=1
        if early or p._stopped() or stop():break
    if p.full_buffer_diagnostics:
        after=p._full_kl(b,old,device)
        if after is not None:diagnostics['full_buffer_kl_after']=after
        diagnostics.update(optimized_transitions=optimized,unique_optimized_transitions=len(unique),optimization_coverage=len(unique)/len(b),
            epochs_completed=epochs_completed,kl_trigger_batch=trigger_batch,full_buffer_diagnostics_complete=int('full_buffer_kl_before' in diagnostics and 'full_buffer_kl_after' in diagnostics))
    variance=float(np.var(b.returns));oldvalues=np.asarray([e.old_value for e in b.entries])
    stats={**diagnostics,**{k:v/max(batches,1) for k,v in totals.items()},'approx_kl':kl_total/max(diagnostic_batches,1),
            'clip_fraction':clip_total/max(diagnostic_batches,1),'kl_early_stop':float(early),'ppo_minibatches':float(batches),
            'explained_variance':1.-float(np.var(b.returns-oldvalues))/variance if variance>1e-12 else 0.,
            'return_mean':float(np.mean(b.returns)),'return_std':float(np.std(b.returns)),
            'advantage_mean':float(np.mean(b.advantages)),'advantage_std':float(np.std(b.advantages))}
    changes=distribution_change(p,b,initial,stop)
    labels=[(e.instance.n_tasks-int(np.count_nonzero(e.observation.remaining_mask)))*4//e.instance.n_tasks for e in b.entries]
    return dict(panel=panel,stats=stats,minibatches=records,first_executed=first,trigger=trigger,day_gradients=day_grad,
                distribution_changes=changes,unique_progress=[sum(labels[i]==q for i in unique) for q in range(4)],
                total_progress=[sum(labels[i]==q for r in records if r['stepped'] for i in r['indices']) for q in range(4)],
                white_advantages=a.detach().cpu().tolist())

def formal_parity_gate(output_dir):
    """Mandatory actual BC4/CUDA/16-path equivalence; no holdout evaluation."""
    import copy
    from pathlib import Path
    from vehicle_task_rl.algorithms.ppo import RolloutBuffer
    from vehicle_task_rl.config import ExperimentConfig
    from vehicle_task_rl.synthetic.day_audit import load_day_instances
    from experiments.critic_probe.trajectory import configure_determinism,load_frozen_parent
    from experiments.tiny_overfit_probe_20261006 import rollout
    from .contract import PARENT_SHA,SEED,panel_plan
    from .runner import fresh_policy
    from . import lifecycle as l
    if not torch.cuda.is_available():raise RuntimeError('Mandatory formal CUDA parity unavailable')
    root=Path(__file__).resolve().parents[2];cfg=ExperimentConfig.load(root/'configs/train_day_v2.yaml')
    stop=lambda:l.elapsed(l.diagnostics(root))>=min(7200,l.LIMIT-1800)
    def equal(a,z):
        if isinstance(a,torch.Tensor):
            if not isinstance(z,torch.Tensor) or not torch.equal(a,z):raise AssertionError('Formal tensor parity mismatch')
        elif isinstance(a,dict):
            if set(a)!=set(z):raise AssertionError('Formal dictionary parity mismatch')
            for k in a:equal(a[k],z[k])
        elif isinstance(a,(tuple,list)):
            if len(a)!=len(z):raise AssertionError('Formal sequence parity mismatch')
            for x,y in zip(a,z):equal(x,y)
        elif a!=z:raise AssertionError('Formal scalar parity mismatch')
    outer=rng_snapshot()
    try:
        configure_determinism();torch.set_num_threads(2)
        parent,schema,_=load_frozen_parent(cfg,cfg.checkpoints_dir/'best_validation.pt',PARENT_SHA,'cuda')
        days=load_day_instances(cfg.processed_dir,'train');selected=[]
        for n in (60,80,100):selected.extend(sorted((x for x in days if x.n_tasks==n),key=lambda x:x.instance_id)[:4])
        plan=panel_plan(selected)[0];mapping={x.instance_id:x for x in selected}
        collector=fresh_policy(parent,schema,stop);collector.model.eval();b=RolloutBuffer()
        for i,day in enumerate(plan):
            if stop():raise TimeoutError('Formal parity gate budget')
            seed=SEED+100000+i;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            rollout(collector.model,mapping[day],schema,deterministic=False,buffer=b,should_stop=stop)
        b.finish(1.,1.)
        if len(b)!=1200 or sum(e.done for e in b.entries)!=16:raise ValueError('Formal parity complete paths required')
        left=fresh_policy(parent,schema,stop);right=fresh_policy(parent,schema,stop)
        left.model.train();right.model.train()
        for m in (left.model,right.model):
            for p in m.parameters():p.grad=torch.full_like(p,.123)
        seed=SEED+1000000;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=rng_snapshot()
        original=left.update(b);after=rng_snapshot();restore_rng(start)
        observed=trace_update(right,b,panel=0,stop=stop)
        if stop():raise TimeoutError('Incomplete formal parity gate')
        equal(left.model.state_dict(),right.model.state_dict());equal(left.optimizer.state_dict(),right.optimizer.state_dict())
        equal(after,rng_snapshot());equal(original,observed['stats'])
        equal([m.training for m in left.model.modules()],[m.training for m in right.model.modules()])
        for a,z in zip(left.model.parameters(),right.model.parameters()):equal(a.grad,z.grad)
        restore_rng(start);expected=[]
        for _ in range(4):expected.extend(torch.randperm(len(b),device='cuda').tolist())
        actual=[i for row in observed['minibatches'] for i in row['indices']]
        if actual!=expected[:len(actual)]:raise AssertionError('Formal original order mismatch')
        if observed['trigger'] is not None and observed['trigger']['stepped']:raise AssertionError('Trigger stepped')
        result=dict(parent_tensors=len(parent.state_dict()),paths=16,states=1200,device='cuda',minibatch_size=32,
            exact_model_adam_rng_grad_mode_indices_trigger=True,parent_sha256=PARENT_SHA,
            ppo_minibatches=original['ppo_minibatches'],kl_trigger_batch=original['kl_trigger_batch'],no_holdout_evaluation=True)
        l.publish_json(Path(output_dir)/'formal_parity.json',result);return result
    finally:restore_rng(outer)
