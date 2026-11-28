"""Bounded MC-zero mean-centering A/B; reuse sealed collection and ownership."""
import argparse
import copy
from contextlib import contextmanager
import math
import os
from pathlib import Path
import sys
import time
import uuid
import torch
from experiments import ppo_actor_baseline_gain_20261010 as gain
from experiments import ppo_action_branch_audit_20261010 as audit
from experiments import ppo_campaign_20261010 as owned
from experiments.ppo_update_attribution import lifecycle as l
from experiments.ppo_mean_center_kernel_20261010 import MeanCenterPPO

RUN='ppo_mean_center_gain_20261010'
EPOCH=1791611900
LIMIT=14400
DEADLINE=1791626300
RESERVE=600
SEED=10091003
NAMES=('centered','std_only')


def make_arms(parent,schema,should_stop=lambda:False):
    arms={}
    for name in NAMES:
        model=copy.deepcopy(parent)
        for p in model.parameters():p.requires_grad_(True);p.grad=None
        optimizer=torch.optim.Adam(model.parameters(),lr=3e-5)
        policy=MeanCenterPPO(model,optimizer,schema,center=name=='centered',top_k=5,
            clip_ratio=.2,entropy_coefficient=.01,value_coefficient=.5,max_grad_norm=.5,
            epochs=4,minibatch_size=32,action_time_features=True,target_kl=.02,
            full_buffer_diagnostics=True,should_stop=should_stop)
        arms[name]=dict(model=model,optimizer=optimizer,ppo=policy,counts=[0]*12)
    return arms


def gain_comparisons(report):
    p=gain.p
    return dict(comparisons={s:{n:p.paired_comparison(report['arms'][n][s],report['initial'][s])
        for n in NAMES} for s in ('train','validation')},candidate_vs_reference={s:
        p.paired_comparison(report['arms']['std_only'][s],report['arms']['centered'][s])
        for s in ('train','validation')},screening={n:p.screening_gate(report['arms'][n],report['initial'])
        for n in NAMES},single_seed_only=True,stable_gain_claim=False,failure_cause_not_proven=True,
        test_evaluation=False,replication_authorized=False)


def source_paths(root):
    root=Path(root)
    # Small selected prior control seals, not a repeated all-artifact sweep.
    prior=[root/'diagnostics/ppo_actor_baseline_gain_20261010'/x for x in
        ('full_gate.json','input_gate.json','budget.json','最终报告.md')]
    prior += [root/'results/ppo_actor_baseline_gain_20261010'/x for x in ('gain_report.json','summary.json')]
    prior += [root/'diagnostics/ppo_action_branch_fixed_20261010'/x for x in ('budget.json','最终报告.md')]
    prior += [root/'results/ppo_action_branch_fixed_20261010'/x for x in ('summary.json','verification_receipt.json')]
    prior += [root/'diagnostics/ppo_action_branch_audit_20261010'/x for x in ('budget.json','最终报告.md')]
    return sorted(set(audit.source_paths(root)+prior+[root/'diagnostics'/RUN/'protocol_frozen.json']))


@contextmanager
def runtime():
    values=dict(RUN=RUN,EPOCH=EPOCH,LIMIT=LIMIT,DEADLINE=DEADLINE,SEED=SEED,NAMES=NAMES,
        make_arms=make_arms,gain_comparisons=gain_comparisons,source_paths=source_paths)
    before={k:getattr(gain,k) for k in values}
    try:
        for k,v in values.items():setattr(gain,k,v)
        with gain.runtime():yield
    finally:
        for k,v in before.items():setattr(gain,k,v)


def worker(root):
    root=Path(root);d=root/'diagnostics'/RUN;out=root/'results'/RUN
    source=l.read(d/'source_gate.json');inputs=l.read(d/'input_gate.json')
    if l.hashes(map(Path,source))!=source or l.hashes(map(Path,inputs['input_hashes']))!=inputs['input_hashes']:
        raise ValueError('Frozen worker source/input differs')
    with runtime():
        code=gain.worker(root)
        if code!=0:return code
        report=gain.verify_gain(root)  # One terminal replay/checkpoint verification only.
    if l.hashes(map(Path,source))!=source or l.hashes(map(Path,inputs['input_hashes']))!=inputs['input_hashes']:
        raise ValueError('Worker changed used source/input/prior controls')
    files=[out/'gain_report.json',out/'protocol.json',out/'metrics.jsonl',out/str(SEED)/'endpoint.json',
        out/str(SEED)/'pair_commit.json',*(root/'checkpoints'/RUN).rglob('*.pt')]
    receipt=dict(worker_pid=os.getpid(),source_hashes=source,input_hashes=inputs['input_hashes'],
        files=l.hashes(files),blocks_completed=6,seed=SEED,parent_finite66=True,
        final_finite66=True,counts={n:report['arms'][n]['counts'] for n in NAMES},
        verified_once=True,epoch=EPOCH,deadline=DEADLINE)
    l.publish_json(out/'verification_receipt.json',receipt)
    row=l.read(out/'summary.json');row.update(status='verified_pending_exit',safety_verified=True,
        receipt_sha256=l.sha(out/'verification_receipt.json'),formal_data_modified=False)
    l.publish_json(out/'summary.json',row)
    return 0


def launch_allowance(budget,*,now):
    start=budget['session_start_utc'];spent=budget['elapsed_seconds']
    if (budget['epoch']!=EPOCH or budget['deadline']!=DEADLINE or budget['limit_seconds']!=LIMIT or
        not all(type(x) in (int,float) and math.isfinite(x) for x in (now,start,spent)) or
        spent<0 or not EPOCH<=start<=now):raise ValueError('Finite continuous active ledger required')
    remaining=min(LIMIT-RESERVE-max(spent+now-start,now-EPOCH),DEADLINE-RESERVE-now)
    if remaining<=0:raise TimeoutError('No compute allowance before original report reserve')
    return remaining


def coordinator(root):
    root=Path(root);d=root/'diagnostics'/RUN;out=root/'results'/RUN
    budget=l.read(d/'budget.json')
    if (budget['epoch']!=EPOCH or budget['deadline']!=DEADLINE or budget['limit_seconds']!=LIMIT or
        budget['sessions']!=1 or budget['owner_pid'] is not None or budget['session_start_utc'] is None or
        budget['elapsed_seconds']<0 or out.exists() or (root/'checkpoints'/RUN).exists()):
        raise ValueError('Fresh owned stage in original window only; no retry')
    launch_allowance(budget,now=time.time())
    token=uuid.uuid4().hex;l.claim(d/'coordinator.claim',pid=os.getpid(),token=token)
    cleanup=True;code=1
    try:
        budget['owner_pid']=os.getpid();l.publish_json(d/'budget.json',budget)
        l.publish_json(d/'coordinator_identity.json',dict(pid=os.getpid(),token=token))
        source=l.read(d/'source_gate.json');gate=l.read(d/'gate.json');inputs=l.read(d/'input_gate.json')
        if (gate['source_hashes']!=source or gate['targeted_exit']!=0 or gate['review_critical']!=0 or gate['review_important']!=0):
            raise ValueError('Current targeted/static gate required')
        if l.hashes(map(Path,source))!=source or l.hashes(map(Path,inputs['input_hashes']))!=inputs['input_hashes']:
            raise ValueError('Frozen source/input changed')
        timeout=launch_allowance(l.read(d/'budget.json'),now=time.time())
        out.mkdir();wt=uuid.uuid4().hex
        with (out/'worker_stdout.log').open('x',encoding='utf-8') as stdout,(out/'worker_stderr.log').open('x',encoding='utf-8') as stderr:
            cleanup=False
            info=owned.execute_owned(root,[sys.executable,'-B','-u','-m','experiments.ppo_mean_center_gain_20261010',
                '--mode','worker','--token',wt,'--supervisor',str(os.getpid())],out=stdout,err=stderr,
                identity=d/'worker_identity.json',ack=d/'worker_ack.json',token=wt,timeout=timeout,
                cleanup_path=d/'worker_cleanup.json')
        cleanup=info['owner_exited'] and info['descendants_exited'];l.publish_json(d/'owner_exit.json',info);l.require_clean_exit(info)
        row=l.read(out/'summary.json');receipt=l.read(out/'verification_receipt.json')
        if (row['status']!='verified_pending_exit' or l.sha(out/'verification_receipt.json')!=row['receipt_sha256'] or
            receipt['worker_pid']!=info['owner_pid'] or receipt['source_hashes']!=source or receipt['input_hashes']!=inputs['input_hashes']):
            raise ValueError('Completed owned receipt required')
        code=0
    except BaseException as exc:
        if not cleanup and (d/'worker_cleanup.json').exists():
            p=l.read(d/'worker_cleanup.json');cleanup=p.get('launcher_exited') is True and p.get('descendants_exited') is True and p.get('active_processes')==0
        l.publish_json(d/'failure.json',dict(error=f'{type(exc).__name__}: {exc}',owned_exit_verified=cleanup))
        if out.exists():
            row=l.read(out/'summary.json') if (out/'summary.json').exists() else {}
            row.pop('aggregate',None);row.update(status='failed',complete=False,error=str(exc),assessment='failed_no_comparison')
            l.publish_json(out/'summary.json',row)
        print(f'coordinator failed: {exc}',flush=True)
    finally:
        if cleanup:
            budget.update(elapsed_seconds=max(l.elapsed(d),time.time()-EPOCH)+5,session_start_utc=None,
                status='pending_coordinator_exit' if code==0 else 'failed',complete=False)
            l.publish_json(d/'budget.json',budget);l.publish_json(d/'coordinator_terminal.json',dict(pid=os.getpid(),returncode=code))
            l.remove_own_claim(d/'coordinator.claim',pid=os.getpid(),token=token)
    return code


def publication_gate(summary,proof,budget,*,observed_session,observed_pid,observed_returncode,locks_clear,now):
    if (type(observed_session) is not int or observed_session<=0 or type(observed_pid) is not int or observed_pid<=0 or
        type(observed_returncode) is not int or observed_returncode!=0 or locks_clear is not True or
        proof['binding']!=dict(session_id=observed_session,actual_pid=observed_pid) or
        proof['terminal']!=dict(pid=observed_pid,returncode=0)):
        raise ValueError('Actual observed coordinator exit0 required')
    l.require_clean_exit(proof['worker']);i=proof['identity']
    if (i['pid']!=proof['worker']['owner_pid'] or i['supervisor_pid']!=observed_pid or
        len({i['pid'],i['launcher_pid'],observed_pid})!=3 or len(i['token'])!=32 or
        proof['ack']!=dict(pid=i['pid'],token=i['token'])):raise ValueError('Owned nonce ACK mismatch')
    if (budget['epoch']!=EPOCH or budget['deadline']!=DEADLINE or budget['limit_seconds']!=LIMIT or
        budget['session_start_utc'] is not None or budget['sessions']!=1):raise ValueError('Original closed ledger required')
    if not math.isfinite(now) or now>=DEADLINE or max(budget['elapsed_seconds'],now-EPOCH)>=LIMIT:
        raise TimeoutError('Original publication budget expired')
    if (summary.get('status')!='verified_pending_exit' or summary.get('blocks_completed')!=6 or summary.get('seed')!=SEED or
        summary.get('training_complete') is not True or summary.get('safety_verified') is not True or summary.get('formal_data_modified') is not False):
        raise ValueError('Six safe paired updates required')
    return dict(summary,status='complete',complete=True,owner_exit_verified=True,coordinator_exit_verified=True)


def finalize(root,*,observed_session,observed_pid,observed_returncode):
    root=Path(root);d=root/'diagnostics'/RUN;out=root/'results'/RUN;started=time.time()
    budget=l.read(d/'budget.json');summary=l.read(out/'summary.json')
    if summary.get('status')!='verified_pending_exit' or budget.get('status')!='pending_coordinator_exit':
        raise ValueError('Only unpublished pending stage may finalize')
    try:
        proof={k:l.read(path) for k,path in dict(worker=d/'owner_exit.json',identity=d/'worker_identity.json',ack=d/'worker_ack.json',
            terminal=d/'coordinator_terminal.json',binding=d/'coordinator_session.json').items()}
        clear=not any(x.exists() for x in (d/'coordinator.claim',d/'supervisor.claim',out/'run.lock',out/'run.lock.claim'))
        row=publication_gate(summary,proof,budget,observed_session=observed_session,observed_pid=observed_pid,
            observed_returncode=observed_returncode,locks_clear=clear,now=time.time())
        if l.sha(out/'verification_receipt.json')!=summary['receipt_sha256']:raise ValueError('Receipt changed')
        receipt=l.read(out/'verification_receipt.json');source=l.read(d/'source_gate.json');inputs=l.read(d/'input_gate.json')
        if (receipt['worker_pid']!=proof['worker']['owner_pid'] or receipt['source_hashes']!=source or receipt['input_hashes']!=inputs['input_hashes'] or
            receipt.get('verified_once') is not True or receipt.get('parent_finite66') is not True or receipt.get('final_finite66') is not True or
            receipt['counts']!={n:[8]*12 for n in NAMES} or receipt['seed']!=SEED or receipt['blocks_completed']!=6 or
            receipt['epoch']!=EPOCH or receipt['deadline']!=DEADLINE):raise ValueError('Finite complete receipt differs')
        if l.hashes(map(Path,receipt['files']))!=receipt['files'] or l.hashes(map(Path,source))!=source or l.hashes(map(Path,inputs['input_hashes']))!=inputs['input_hashes']:
            raise ValueError('Sealed final source/input/report/checkpoint changed')
        spent=max(budget['elapsed_seconds'],time.time()-EPOCH)+RESERVE
        if spent>=LIMIT or time.time()+RESERVE>=DEADLINE:raise TimeoutError('Report reserve exhausted')
        report=l.read(out/'gain_report.json');aggregate=gain_comparisons(report)
        budget.update(elapsed_seconds=spent,complete=True,status='complete');l.publish_json(d/'budget.json',budget)
        row.update(aggregate=aggregate,elapsed_seconds=spent,assessment='single_factor_mean_center_short_gain',
            causal_claim=False,stable_gain_claim=False,test_evaluation=False,resume_authorized=False)
        l.publish_json(out/'summary.json',row)
        if time.time()-started+5>RESERVE or time.time()>=DEADLINE:raise TimeoutError('Actual tail exceeded reserve')
        return dict(complete=True,seed=SEED,blocks=6,elapsed_seconds=spent)
    except BaseException as exc:
        summary.pop('aggregate',None);summary.update(status='failed_closure',complete=False,assessment='failed_no_comparison',error=str(exc))
        l.publish_json(out/'summary.json',summary)
        budget.update(elapsed_seconds=max(budget['elapsed_seconds'],time.time()-EPOCH)+5,complete=False,status='failed');l.publish_json(d/'budget.json',budget);raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=('coordinator','worker'),required=True)
    parser.add_argument('--token');parser.add_argument('--supervisor',type=int);args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    if args.mode=='coordinator':return coordinator(root)
    l.handshake(root/'diagnostics'/RUN,'worker',args.token,args.supervisor)
    return worker(root)


if __name__=='__main__':raise SystemExit(main())
