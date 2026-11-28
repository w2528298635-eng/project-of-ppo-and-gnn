"""Bounded frozen-BC paired action continuations, not a PPO training run."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import sys
import time
import uuid
import numpy as np
import torch
from experiments.critic_probe.trajectory import sha, REWARD_SCALE, load_day_verified, load_frozen_parent, configure_determinism
from experiments.critic_probe.runner import atomic_json
from experiments.tiny_overfit_probe_20261006 import new_env
from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template
from vehicle_task_rl.training.teachers import pair_action_index
from vehicle_task_rl.domain import DatasetSplit

RUN='ppo_action_branch_audit_20261010'
EPOCH=1791611900
LIMIT=14400
DEADLINE=EPOCH+LIMIT
RESERVE=600


def alternative_index(logits, chosen):
    values=np.asarray(logits,dtype=np.float64)
    if values.ndim!=1 or len(values)<2 or not np.isfinite(values).all() or type(chosen) is not int or not 0<=chosen<len(values):
        raise ValueError('Two finite candidates and a valid original index required')
    values=values.copy();values[chosen]=-np.inf
    return int(np.argmax(values))


def restore_prefix(day, prefix, should_stop):
    env=new_env();obs=env.reset(day);reward=0.
    for pair in prefix:
        if should_stop():raise TimeoutError('Before complete pair')
        if len(pair)!=2 or any(type(x) is not int for x in pair):raise ValueError('Integer prefix pairs required')
        obs,r,done,_=env.step(pair_action_index(env,tuple(pair)));reward+=r
        if done:raise ValueError('Prefix already terminal')
    return env,obs,reward


def state_signature(env):
    # Unfinished tasks intentionally use NaN completion times; canonicalize missing values.
    return [[None if isinstance(x,float) and math.isnan(x) else x for x in getattr(env,k).tolist()]
        for k in ('vehicle_available','vehicle_last_task','remaining_mask','completion_min','assigned_vehicle')]


def continuation(model,day,schema,prefix,first,template,signature,should_stop):
    env,obs,total=restore_prefix(day,prefix,should_stop)
    if state_signature(env)!=signature:raise ValueError('Paired prefix state differs')
    suffix=0.;actions=[list(p) for p in prefix];pair=list(first)
    while env.remaining_mask.any():
        if should_stop():raise TimeoutError('Incomplete branch discarded')
        if len(actions)>len(prefix):
            graph=build_state_graph(day,obs,schema,5,template=template,action_time_features=True)
            if not np.array_equal(graph.action_pairs,env.feasible_actions()):raise ValueError('Candidate order differs')
            logits,value=model(graph.to(next(model.parameters()).device))
            if not torch.isfinite(logits).all() or not torch.isfinite(value).all():raise ValueError('Nonfinite continuation')
            pair=[int(x) for x in graph.action_pairs[int(torch.argmax(logits).item())]]
        obs,r,done,_=env.step(pair_action_index(env,tuple(pair)));suffix+=r;total+=r;actions.append(pair)
    metrics=asdict(compute_metrics(env))
    if (len(actions)!=day.n_tasks or sorted(p[1] for p in actions)!=list(range(day.n_tasks)) or not done
        or metrics['makespan']>720 or not math.isclose(-total*REWARD_SCALE,metrics['total_tardiness'],abs_tol=1e-7)):
        raise ValueError('Incomplete/unsafe reward schedule')
    return dict(**metrics,actions=actions,total_reward=total,suffix_return=suffix,complete=True)


def branch_pair(model,day,schema,prefix,original,*,step,cached_mc,cached_value,adv_oldv,adv_zero,should_stop=lambda:False):
    if (day.split!=DatasetSplit.TRAIN or type(step) is not int or not 0<=step<day.n_tasks or len(prefix)!=step
        or len(original)!=2 or any(type(x) is not int for x in original)
        or any(not math.isfinite(x) for x in (cached_mc,cached_value,adv_oldv,adv_zero))):raise ValueError('Finite TRAIN pair required')
    if should_stop():raise TimeoutError('Before pair')
    mode=model.training;model.eval()
    try:
        with torch.no_grad():
            env,obs,_=restore_prefix(day,prefix,should_stop);signature=state_signature(env)
            template=build_state_graph_template(day,schema)
            graph=build_state_graph(day,obs,schema,5,template=template,action_time_features=True)
            if not np.array_equal(graph.action_pairs,env.feasible_actions()):raise ValueError('Original mask differs')
            chosen=pair_action_index(env,tuple(original))
            logits,value=model(graph.to(next(model.parameters()).device));value=float(value)
            if not math.isclose(value,cached_value,rel_tol=2e-5,abs_tol=2e-5):raise ValueError('Cached BC value differs')
            alt=alternative_index(logits.detach().cpu().numpy().reshape(-1),chosen)
            alternative=[int(x) for x in graph.action_pairs[alt]]
            probabilities=torch.softmax(logits.reshape(-1),dim=0).cpu().tolist()
            a=continuation(model,day,schema,prefix,original,template,signature,should_stop)
            b=continuation(model,day,schema,prefix,alternative,template,signature,should_stop)
            if should_stop():raise TimeoutError('Before paired commit')
            row=dict(instance_id=day.instance_id,scale=day.n_tasks,step=step,progress=step/day.n_tasks,
                original_action=list(original),alternative_action=alternative,original_probability=probabilities[chosen],
                alternative_probability=probabilities[alt],candidate_count=len(probabilities),cached_mc=cached_mc,cached_value=cached_value,
                adv_oldv=adv_oldv,adv_zero=adv_zero,original=a,alternative=b,
                paired_return_delta=a['suffix_return']-b['suffix_return'],
                cached_random_minus_greedy_return=cached_mc-a['suffix_return'],complete=True)
            json.dumps(row,allow_nan=False);return row
    finally:model.train(mode)


def signal_summary(rows):
    active=[x for x in rows if abs(x['paired_return_delta'])>1e-10]
    counts={n:sum(x[f'adv_{n}']*x['paired_return_delta']>0 for x in active) for n in ('oldv','zero')}
    return dict(non_tie_pairs=len(active),tie_pairs=len(rows)-len(active),
        **{f'{n}_agreement_count':counts[n] for n in counts},
        **{f'{n}_agreement_fraction':counts[n]/len(active) if active else None for n in counts},
        cause_proven=False,not_Q_or_expectation=True,ppo_gain_claim=False)


def read_receipt_rows(out,receipt):
    rows=[]
    for name,digest in receipt['files'].items():
        if not re.fullmatch(r'pair-\d{2}\.json',name) or not re.fullmatch('[a-f0-9]{64}',digest):raise ValueError('Invalid pair seal')
        path=Path(out)/name
        if sha(path)!=digest:raise ValueError('Pair receipt seal changed')
        row=json.loads(path.read_text(encoding='utf-8'))
        if row.get('complete') is not True:raise ValueError('Incomplete sealed pair')
        rows.append(row)
    return rows


def publication_gate(summary,proof,budget,*,observed_session,observed_pid,observed_returncode,locks_clear,now):
    from experiments.ppo_update_attribution import lifecycle as l
    if (type(observed_session) is not int or observed_session<=0 or type(observed_pid) is not int or observed_pid<=0
        or type(observed_returncode) is not int or observed_returncode!=0 or locks_clear is not True
        or proof['binding']!=dict(session_id=observed_session,actual_pid=observed_pid)
        or proof['terminal']['pid']!=observed_pid or proof['terminal']['returncode']!=0):raise ValueError('Actual coordinator exit binding required')
    l.require_clean_exit(proof['worker'])
    ident=proof['worker_identity'];token=ident['token']
    if (ident['pid']!=proof['worker']['owner_pid'] or ident['supervisor_pid']!=observed_pid
        or len({ident['pid'],ident['launcher_pid'],observed_pid})!=3 or not re.fullmatch('[a-f0-9]{32}',token)
        or proof['worker_ack']!=dict(pid=ident['pid'],token=token)):raise ValueError('Actual worker nonce ACK differs')
    if (budget['epoch']!=EPOCH or budget['deadline']!=DEADLINE or budget['limit_seconds']!=LIMIT
        or budget['session_start_utc'] is not None or budget['sessions']!=1):raise ValueError('Original closed ledger required')
    if not math.isfinite(now) or now>=DEADLINE or max(budget['elapsed_seconds'],now-EPOCH)>=LIMIT:raise TimeoutError('Publication budget expired')
    if (summary.get('status')!='verified_pending_exit' or summary.get('pairs_completed')!=36
        or summary.get('branches_completed')!=72 or summary.get('weights_unchanged') is not True
        or summary.get('safety_verified') is not True or summary.get('formal_data_modified') is not False):raise ValueError('Full verified receipt required')
    row=dict(summary);row.update(status='complete',complete=True,training_complete=True,
        owner_exit_verified=True,coordinator_exit_verified=True)
    return row


def source_paths(root):
    root=Path(root)
    return sorted(set(p for folder in ('src','experiments','tests') for p in (root/folder).rglob('*.py')))


def hashes(paths):
    return {str(Path(p).resolve()):sha(p) for p in paths}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def validate_exposure(records,inputs,days):
    ids=inputs['training_ids']
    if (len(ids)!=12 or len(set(ids))!=12 or [r['instance_id'] for r in records]!=ids
        or any(sum(r['scale']==n for r in records)!=4 for n in (60,80,100))):
        raise ValueError('Ordered distinct four-per-scale frozen TRAIN panel required')
    for record in records:
        name=record['instance_id'];day=days.get(name)
        if (day is None or day.split!=DatasetSplit.TRAIN or day.instance_id!=name
            or day.n_tasks!=record['scale'] or not name.startswith(f"train-{record['scale']}-")):
            raise ValueError('Frozen TRAIN day/scale identity differs')
    return [(r['instance_id'],s) for r in records for s in (0,r['scale']//2,9*r['scale']//10)]


def worker(root):
    from experiments import ppo_gradient_components_20261009 as g
    from experiments.ppo_update_attribution import lifecycle as l
    from vehicle_task_rl.config import ExperimentConfig
    from vehicle_task_rl.synthetic.day_audit import load_day_instances
    root=Path(root);d=root/'diagnostics'/RUN;out=root/'results'/RUN
    stop=lambda:time.time()>=DEADLINE-RESERVE
    row=dict(status='running',complete=False,pairs_completed=0,branches_completed=0,formal_data_modified=False)
    try:
        with l.RunLock(out):
            configure_determinism();torch.set_num_threads(2)
            if not torch.cuda.is_available():raise RuntimeError('Frozen CUDA audit required')
            inputs=read(d/'input_gate.json');source=read(d/'source_gate.json')
            if hashes(map(Path,source))!=source or hashes(map(Path,inputs['input_hashes']))!=inputs['input_hashes']:raise ValueError('Frozen entry inputs changed')
            cfg=ExperimentConfig.load(root/'configs/train_day_v2.yaml')
            model,schema,_=load_frozen_parent(cfg,cfg.checkpoints_dir/'best_validation.pt',inputs['parent_hash'],'cuda')
            weights={k:v.detach().clone() for k,v in model.state_dict().items()}
            if len(weights)!=66 or any(not torch.isfinite(v).all() for v in weights.values()):raise ValueError('Parent finite66 required')
            rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state_all()
            records=[load_day_verified(Path(e['path']),e['sha256']) for e in inputs['entries']]
            if [e['instance_id'] for e in inputs['entries']]!=[r['instance_id'] for r in records]:raise ValueError('Gate entry identity differs')
            days={x.instance_id:x for x in load_day_instances(cfg.processed_dir,'train')}
            expected=validate_exposure(records,inputs,days)
            mc=torch.cat([torch.as_tensor(g.validate_record(x),dtype=torch.float32) for x in records])
            values=torch.cat([torch.as_tensor(x['old_values'],dtype=torch.float32) for x in records])
            oldv=g.normalize_advantages(mc-values);zero=g.normalize_advantages(mc)
            protocol=dict(run=RUN,epoch=EPOCH,deadline=DEADLINE,training_ids=inputs['training_ids'],steps='0,n//2,9*n//10',
                alternative='highest BC logit excluding cached original; candidate-order ties',continuation='frozen BC greedy',
                normalization_pool='12 cached random paths / 960 states; not an actual PPO buffer',
                cached_future_policy_differs=True,not_Q_or_expectation=True,optimization_calls=0,sampling_calls=0,test_evaluation=False)
            atomic_json(out/'protocol.json',protocol)
            seals={};cursor=0;rows=[]
            for record in records:
                day=days[record['instance_id']];n=day.n_tasks
                # Verify cached complete reward/mask/order once, not again in coordinator/root.
                g.replay_selected(day,schema,record,oldv[cursor:cursor+n],should_stop=stop)
                for step in g.selected_steps(n):
                    item=branch_pair(model,day,schema,[tuple(p) for p in record['actions'][:step]],tuple(record['actions'][step]),
                        step=step,cached_mc=float(mc[cursor+step]),cached_value=float(values[cursor+step]),
                        adv_oldv=float(oldv[cursor+step]),adv_zero=float(zero[cursor+step]),should_stop=stop)
                    item['pair']=len(rows);name=f'pair-{len(rows):02d}.json'
                    atomic_json(out/name,item);seals[name]=sha(out/name);rows.append(item)
                    row.update(pairs_completed=len(rows),branches_completed=2*len(rows));atomic_json(out/'summary.json',row)
                    print(json.dumps(dict(event='paired_branch_complete',pairs=len(rows),elapsed=time.time()-EPOCH)),flush=True)
                cursor+=n
            if [(x['instance_id'],x['step']) for x in rows]!=expected or len(rows)!=36 or cursor!=960:raise ValueError('Frozen pair exposure differs')
            if any(not torch.equal(v,weights[k]) for k,v in model.state_dict().items()) or any(p.grad is not None for p in model.parameters()):raise ValueError('Read-only BC weights/grad changed')
            if not torch.equal(rng,torch.get_rng_state()) or any(not torch.equal(a,b) for a,b in zip(cuda_rng,torch.cuda.get_rng_state_all())):raise ValueError('Read-only RNG changed')
            after_source=hashes(map(Path,source));after_inputs=hashes(map(Path,inputs['input_hashes']))
            if after_source!=source or after_inputs!=inputs['input_hashes']:raise ValueError('Used sources/inputs changed')
            receipt=dict(files=seals,worker_pid=os.getpid(),source_hashes=source,input_hashes=after_inputs,
                protocol_sha256=sha(out/'protocol.json'),validated_once=True,parent_finite66=True,
                weights_unchanged=True,pairs_completed=36,branches_completed=72,epoch=EPOCH,deadline=DEADLINE)
            atomic_json(out/'verification_receipt.json',receipt)
            row.update(status='verified_pending_exit',safety_verified=True,weights_unchanged=True,
                receipt_sha256=sha(out/'verification_receipt.json'),sampling_calls=0,optimization_calls=0)
            atomic_json(out/'summary.json',row)
        return 0
    except BaseException as exc:
        row.update(status='failed',complete=False,error=f'{type(exc).__name__}: {exc}',assessment='failed_no_comparison')
        row.pop('aggregate',None);atomic_json(out/'summary.json',row);raise


def worker_command(supervisor,token):
    return [sys.executable,'-B','-u','-m','experiments.ppo_action_branch_audit_20261010',
        '--mode','worker','--token',token,'--supervisor',str(supervisor)]


def coordinator(root):
    from experiments import ppo_campaign_20261010 as owned
    from experiments.ppo_update_attribution import lifecycle as l
    root=Path(root);d=root/'diagnostics'/RUN;out=root/'results'/RUN;token=uuid.uuid4().hex
    budget=read(d/'budget.json')
    # A refused retry owns neither the old ledger nor its results.
    if (budget['epoch']!=EPOCH or budget['deadline']!=DEADLINE or budget['session_start_utc']!=EPOCH
        or budget['sessions']!=1 or budget['owner_pid'] is not None or out.exists()):raise ValueError('Fresh single audit only; no retry')
    l.claim(d/'coordinator.claim',pid=os.getpid(),token=token);cleanup=True;code=1
    try:
        budget['owner_pid']=os.getpid();atomic_json(d/'budget.json',budget)
        atomic_json(d/'coordinator_identity.json',dict(pid=os.getpid(),token=token))
        gate=read(d/'gate.json');source=read(d/'source_gate.json');inputs=read(d/'input_gate.json')
        if gate['targeted_exit']!=0 or gate['review_critical']!=0 or gate['review_important']!=0 or gate['source_hashes']!=source:raise ValueError('Targeted/review gate not current')
        if hashes(map(Path,source))!=source or hashes(map(Path,inputs['input_hashes']))!=inputs['input_hashes']:raise ValueError('Frozen pre-worker identity changed')
        timeout=DEADLINE-time.time()-RESERVE
        if timeout<=0:raise TimeoutError('No new computation after budget')
        out.mkdir();worker_token=uuid.uuid4().hex
        with (out/'worker_stdout.log').open('x',encoding='utf-8') as stdout,(out/'worker_stderr.log').open('x',encoding='utf-8') as stderr:
            # Log-open failures precede ownership transfer and can close safely.
            cleanup=False
            info=owned.execute_owned(root,worker_command(os.getpid(),worker_token),
                out=stdout,err=stderr,identity=d/'worker_identity.json',ack=d/'worker_ack.json',token=worker_token,
                timeout=timeout,cleanup_path=d/'worker_cleanup.json')
        cleanup=info['owner_exited'] and info['descendants_exited'];atomic_json(d/'owner_exit.json',info);l.require_clean_exit(info)
        summary=read(out/'summary.json')
        if summary['status']!='verified_pending_exit' or sha(out/'verification_receipt.json')!=summary['receipt_sha256']:raise ValueError('Verified worker receipt required')
        receipt=read(out/'verification_receipt.json')
        if receipt['worker_pid']!=info['owner_pid'] or receipt['source_hashes']!=source or receipt['input_hashes']!=inputs['input_hashes']:raise ValueError('Receipt identity differs')
        code=0
    except BaseException as exc:
        if not cleanup and (d/'worker_cleanup.json').exists():
            proof=read(d/'worker_cleanup.json');cleanup=proof.get('launcher_exited') is True and proof.get('descendants_exited') is True and proof.get('active_processes')==0
        atomic_json(d/'failure.json',dict(error=f'{type(exc).__name__}: {exc}',owned_exit_verified=cleanup))
        if out.exists():
            row=read(out/'summary.json') if (out/'summary.json').exists() else {}
            row.pop('aggregate',None);row.update(status='failed',complete=False,assessment='failed_no_comparison',error=str(exc));atomic_json(out/'summary.json',row)
        print(f'coordinator failed: {exc}',flush=True)
    finally:
        if cleanup:
            budget.update(session_start_utc=None,elapsed_seconds=max(budget['elapsed_seconds'],time.time()-EPOCH)+5,
                status='pending_coordinator_exit' if code==0 else 'failed',complete=False)
            atomic_json(d/'budget.json',budget);atomic_json(d/'coordinator_terminal.json',dict(pid=os.getpid(),returncode=code))
            l.remove_own_claim(d/'coordinator.claim',pid=os.getpid(),token=token)
    return code


def finalize(root,*,observed_session,observed_pid,observed_returncode):
    root=Path(root);d=root/'diagnostics'/RUN;out=root/'results'/RUN;started=time.time()
    budget=read(d/'budget.json');summary=read(out/'summary.json')
    if summary.get('status')!='verified_pending_exit' or budget.get('status')!='pending_coordinator_exit':
        raise ValueError('Only an unpublished pending audit may be finalized; no retry mutation')
    try:
        proof={k:read(p) for k,p in dict(worker=d/'owner_exit.json',worker_identity=d/'worker_identity.json',worker_ack=d/'worker_ack.json',
            terminal=d/'coordinator_terminal.json',binding=d/'coordinator_session.json').items()}
        clear=not any(p.exists() for p in (d/'coordinator.claim',out/'run.lock',out/'run.lock.claim',d/'supervisor.claim'))
        row=publication_gate(summary,proof,budget,observed_session=observed_session,observed_pid=observed_pid,
            observed_returncode=observed_returncode,locks_clear=clear,now=time.time())
        if sha(out/'verification_receipt.json')!=summary['receipt_sha256']:raise ValueError('Receipt seal changed')
        receipt=read(out/'verification_receipt.json');inputs=read(d/'input_gate.json');source=read(d/'source_gate.json')
        if (receipt.get('validated_once') is not True or receipt.get('parent_finite66') is not True
            or receipt.get('worker_pid')!=proof['worker']['owner_pid'] or receipt.get('pairs_completed')!=36 or receipt.get('branches_completed')!=72
            or receipt['source_hashes']!=source or receipt['input_hashes']!=inputs['input_hashes']
            or receipt['epoch']!=EPOCH or receipt['deadline']!=DEADLINE or sha(out/'protocol.json')!=receipt['protocol_sha256']):raise ValueError('Verified receipt identity differs')
        if hashes(map(Path,source))!=source or hashes(map(Path,inputs['input_hashes']))!=inputs['input_hashes']:raise ValueError('Used identities changed after exit')
        rows=read_receipt_rows(out,receipt)
        if len(rows)!=36 or [x['pair'] for x in rows]!=list(range(36)):raise ValueError('Sealed pair coverage changed')
        spent=max(budget['elapsed_seconds'],time.time()-EPOCH)+RESERVE
        if spent>=LIMIT or time.time()+RESERVE>=DEADLINE:raise TimeoutError('Final report reserve exhausted')
        aggregate=dict(all=signal_summary(rows),by_scale={str(n):signal_summary([x for x in rows if x['scale']==n]) for n in (60,80,100)},
            by_progress={str(p):signal_summary([x for x in rows if math.isclose(x['progress'],p)]) for p in (0.,.5,.9)},
            paired_original_win_tie_loss=[sum(x['paired_return_delta']>1e-10 for x in rows),sum(abs(x['paired_return_delta'])<=1e-10 for x in rows),sum(x['paired_return_delta']< -1e-10 for x in rows)],
            cached_future_policy_differs=True,single_continuation_per_action=True,not_Q_or_expectation=True,ppo_gain_claim=False,cause_proven=False)
        budget.update(complete=True,status='complete',elapsed_seconds=spent);atomic_json(d/'budget.json',budget)
        row.update(aggregate=aggregate,elapsed_seconds=spent,assessment='fixed_action_branch_description');atomic_json(out/'summary.json',row)
        if time.time()-started+5>RESERVE or time.time()>=DEADLINE:raise TimeoutError('Actual final tail exceeded reserve')
        return dict(complete=True,pairs=36,branches=72,elapsed_seconds=spent)
    except BaseException as exc:
        summary.pop('aggregate',None);summary.update(complete=False,status='failed_closure',assessment='failed_no_comparison',error=str(exc));atomic_json(out/'summary.json',summary)
        budget.update(complete=False,status='failed',elapsed_seconds=max(budget['elapsed_seconds'],time.time()-EPOCH)+5);atomic_json(d/'budget.json',budget);raise


def main():
    from experiments.ppo_update_attribution import lifecycle as l
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=('coordinator','worker'),required=True)
    parser.add_argument('--token');parser.add_argument('--supervisor',type=int);args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    if args.mode=='coordinator':return coordinator(root)
    l.handshake(root/'diagnostics'/RUN,'worker',args.token,args.supervisor)
    return worker(root)


if __name__=='__main__':raise SystemExit(main())
