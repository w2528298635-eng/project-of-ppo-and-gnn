"""Fail-closed unique ownership, continuous preparation budget and publication."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import numpy as np
import torch
from experiments.critic_probe.runner import atomic_json,capture_identity,load_probe_checkpoint
from experiments.critic_probe.trajectory import sha,configure_determinism,load_frozen_parent
from experiments.critic_warmup_probe import FORMAL_CONFIG
from experiments.ppo_signal_factorial_20261009 import wait_owned_worker
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.synthetic.budget import RunBudget
from vehicle_task_rl.synthetic.day_audit import load_day_instances
from vehicle_task_rl.training.day_entrypoint import RunLock
from .contract import panel_plan,PARENT_SHA,SEED,EXPECTED_STATES
from .runner import json_native,run_panel,validate_panel,write_panel,panel_payload_sha256

RUN='ppo_update_attribution_20261009'
EPOCH=1791535557
LIMIT=14400
DEADLINE=EPOCH+LIMIT

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def publish_json(path,row):atomic_json(path,json_native(row))
def diagnostics(root):return Path(root)/'diagnostics'/RUN

def elapsed(d):
    state=read(Path(d)/'budget.json');start=state['session_start_utc']
    ledger=float(state['elapsed_seconds'])+(max(0.,time.time()-start) if start is not None else 0.)
    return max(ledger,time.time()-state['epoch'])

def source_paths(root):
    root=Path(root)
    return sorted([* (root/'experiments/ppo_update_attribution').glob('*.py'),
       * (root/'tests/day').glob('test_ppo_update_attribution_*.py'),diagnostics(root)/'coordinator.py',
       root/'docs/superpowers/specs/2026-10-09-ppo-update-attribution-design.md',
       root/'docs/superpowers/plans/2026-10-09-ppo-update-attribution.md'])

def hashes(paths):return {str(Path(p).resolve()):sha(p) for p in paths}

def prior_paths(root):
    root=Path(root);own=set(source_paths(root));paths=[]
    for folder in ('results','checkpoints','experiments','tests','snapshots'):
        paths.extend(p for p in (root/folder).rglob('*') if p.is_file() and p not in own
           and not p.is_relative_to(root/folder/RUN) and not p.is_relative_to(root/'experiments/ppo_update_attribution')
           and (folder in ('results','checkpoints','snapshots') or p.suffix=='.py'))
    for d in (root/'diagnostics').glob('*'):
        if d.is_dir() and d.name!=RUN:paths.extend(p for p in d.iterdir() if p.is_file() and p.suffix in ('.json','.md','.py','.yaml','.yml'))
    return sorted(set(paths))

def capture_baseline(root):
    started=time.monotonic()
    row=dict(source=hashes(source_paths(root)),protected=capture_identity({**FORMAL_CONFIG,'project_root':str(root)}),prior=hashes(prior_paths(root)))
    return row,time.monotonic()-started

def require_baseline(a,b):
    if set(a)!={'source','protected','prior'} or a!=b:raise ValueError('Source/protected/prior identity changed')

def freeze_inputs(root):
    root=Path(root);cfg=ExperimentConfig.load(root/'configs/train_day_v2.yaml');parent=cfg.checkpoints_dir/'best_validation.pt'
    if sha(parent)!=PARENT_SHA:raise ValueError('Frozen BC parent SHA mismatch')
    payload=torch.load(parent,map_location='cpu',weights_only=False)
    if len(payload['model_state'])!=66 or any(not torch.isfinite(t).all() for t in payload['model_state'].values()):raise ValueError('Parent finite66 required')
    days=load_day_instances(cfg.processed_dir,'train');selected=[]
    for n in (60,80,100):
        group=sorted((d for d in days if d.n_tasks==n),key=lambda d:d.instance_id)
        if len(group)!=100:raise ValueError('Original TRAIN population changed')
        selected.extend(group[:4])
    plan=panel_plan(selected);manifest=read(cfg.processed_dir/'manifest.json')
    selected_ids={d.instance_id for d in selected}
    files=[parent,root/'configs/train_day_v2.yaml',root/'configs/base.yaml',root/'configs/synthetic_day_v2.yaml',
           cfg.processed_dir/'manifest.json',cfg.processed_dir/'normalization.json',cfg.processed_dir/'audit_after.json']
    files.extend(cfg.processed_dir/r['instance_path'] for r in manifest['records'] if r['instance_id'] in selected_ids)
    return dict(input_hashes=hashes(files),training_ids=[d.instance_id for d in selected],panels=plan,parent_hash=PARENT_SHA,parent_tensor_count=66)

def claim(path,*,pid,token):
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(dict(pid=pid,token=token),f)

def remove_own_claim(path,*,pid,token):
    if not Path(path).is_file() or read(path)!=dict(pid=pid,token=token):raise ValueError('Missing/foreign ownership claim')
    Path(path).unlink()

def require_clean_exit(info):
    if (info.get('owner_exited') is not True or info.get('descendants_exited') is not True or
        info.get('timed_out') is not False or info.get('descendant_cleanup_required') is not False or
        any(type(info.get(k)) is not int or info[k]!=0 for k in ('actual_returncode','launcher_returncode','returncode'))):
        raise ValueError('Actual/launcher/descendant clean exits required')

def stage_gate(root,source,*,elapsed,reserve):
    d=diagnostics(root)
    if elapsed>=7200 or elapsed>=LIMIT-reserve:raise TimeoutError('Gate cap or computation deadline')
    if (Path(root)/'results'/RUN/'summary.json').exists():raise ValueError('Existing terminal stage; no retry')
    for name in ('targeted_gate.json','review_gate.json'):
        g=read(d/name)
        if g.get('source_hashes')!=source or g.get('returncode')!=0:raise ValueError('Source-bound targeted/review gate required')
        if name.startswith('review'):
            if g.get('critical')!=0 or g.get('important')!=0:raise ValueError('Blocking static review finding')
        else:require_clean_exit(g)

def failure_summary(error,*,panels):
    return dict(status='failed',complete=False,panels_completed=panels,error=str(error),resume_authorized=False,
                causal_claim=False,ppo_gain_claim=False,assessment='failed_no_comparison')

def verify_panels(root):
    root=Path(root);r=root/'results'/RUN;reports=[]
    inputs=read(diagnostics(root)/'input_gate.json');seals=read(r/'summary.json').get('report_seals',[])
    if len(seals)!=3 or [x.get('panel') for x in seals]!=list(range(3)):raise ValueError('Three owned report seals required')
    for index in range(3):
        report_path=r/f'panel-{index}.json'
        if sha(report_path)!=seals[index]['sha256']:raise ValueError('Committed report SHA changed')
        row=read(report_path);validate_panel(row)
        if row['panel']!=index:raise ValueError('Panel identity mismatch')
        plan=inputs['panels'][index]
        if [x['instance_id'] for x in row['paths']]!=plan:raise ValueError('Frozen input path order changed')
        if any(x['day']!=plan[x['trajectory']] or x.get('panel')!=index for x in row['rows']):raise ValueError('Frozen panel row identity changed')
        path=Path(row['final']['path'])
        if path.resolve()!=(root/'checkpoints'/RUN/f'panel-{index}.pt').resolve() or sha(path)!=row['final']['pointer_sha256']:
            raise ValueError('Final checkpoint path/SHA mismatch')
        pointer=torch.load(path,map_location='cpu',weights_only=False)
        if pointer['sha256']!=row['final']['generation_sha256']:raise ValueError('Final generation mismatch')
        saved=load_probe_checkpoint(path);weights=saved['model_state']
        if saved['panel']!=index or saved['resume_authorized'] is not False or len(weights)!=66 or any(not torch.isfinite(t).all() for t in weights.values()):
            raise ValueError('Finite66 committed checkpoint required')
        if saved.get('panel_payload_sha256')!=panel_payload_sha256(row):raise ValueError('Checkpoint/report payload binding changed')
        reports.append(row)
    if sum(x['states_completed'] for x in reports)!=3840:raise ValueError('Incomplete state total')
    counts={}
    for row in reports:
        for path in row['paths']:counts[path['instance_id']]=counts.get(path['instance_id'],0)+1
    if set(counts)!=set(inputs['training_ids']) or len(counts)!=12 or set(counts.values())!={4}:raise ValueError('Original twelve days exactly four times required')
    return reports

def publication_budget(d,*,extra_reserve):
    if not math.isfinite(extra_reserve) or extra_reserve<5:raise ValueError('Positive adequate publication reserve required')
    state=read(d/'budget.json')
    if state['session_start_utc'] is not None:raise ValueError('Actual owners must close active ledger before publication')
    value=max(elapsed(d),state['elapsed_seconds'])+extra_reserve
    state.update(elapsed_seconds=value,complete=False);publish_json(d/'budget.json',state)
    if value>=LIMIT or time.time()>=state['deadline']:raise TimeoutError('Continuous publication budget exhausted')
    return value

def aggregate_reports(reports):
    panels=[]
    for row in reports:
        changes=row['trace']['distribution_changes']
        def group(xs):
            k=np.asarray([x['kl_initial_to_final'] for x in xs],dtype=float)
            return dict(states=len(xs),categorical_kl_initial_to_final_mean=float(k.mean()),p95=float(np.quantile(k,.95)),maximum=float(k.max()),
                task_flip_fraction=float(np.mean([x['task_flip'] for x in xs])),vehicle_flip_fraction=float(np.mean([x['vehicle_flip'] for x in xs])),
                sampled_action_probability_change_mean=float(np.mean([x['final_action_probability']-x['initial_action_probability'] for x in xs])))
        panels.append(dict(panel=row['panel'],advantages=row['advantages'],day_gradients=row['trace']['day_gradients'],
            update_stats=row['trace']['stats'],unique_progress=row['trace']['unique_progress'],total_progress=row['trace']['total_progress'],
            first_executed=row['trace']['first_executed'],trigger=row['trace']['trigger'],distribution=group(changes),
            distribution_by_day={k:group([x for x in changes if x['day']==k]) for k in sorted({x['day'] for x in changes})},
            distribution_by_progress={str(q):group([x for x in changes if x['progress_quartile']==q]) for q in range(4)}))
    return dict(panels=panels,description_only=True,not_q_or_expected_return=True,no_validation_or_test_evaluation=True)

def finalize(root,*,observed_session,observed_pid,observed_returncode,extra_reserve):
    if type(observed_returncode) is not int or observed_returncode!=0 or type(observed_session) is not int or observed_session<=0:
        raise ValueError('Root actual persistent-session observation required, not terminal JSON')
    root=Path(root);d=diagnostics(root);r=root/'results'/RUN;started=time.time()
    expected=read(d/'coordinator_session.json');terminal=read(d/'coordinator_terminal.json')
    if expected!=dict(session_id=observed_session,actual_pid=observed_pid) or terminal['pid']!=observed_pid or terminal['returncode']!=0:
        raise ValueError('Observed coordinator identity mismatch')
    require_clean_exit(read(d/'owner_exit.json'));require_clean_exit(read(d/'full_gate.json'))
    if any(p.exists() for p in (d/'coordinator.claim',d/'supervisor.claim',r/'run.lock',r/'run.lock.claim')):raise ValueError('Owned locks/claims remain')
    row=read(r/'summary.json')
    if row.get('status')!='pending_coordinator_exit' or row.get('safety_verified') is not True or row.get('formal_data_modified') is not False:
        raise ValueError('Safe complete worker pending state required')
    base=elapsed(d)
    def accounting():return max(base+max(0.,time.time()-started)+5,time.time()-read(d/'budget.json')['epoch']+5)
    def check():
        state=read(d/'budget.json')
        if accounting()>=LIMIT or time.time()>=state['deadline'] or time.time()-started+5>extra_reserve:
            raise TimeoutError('Publication exceeded deadline or reserved actual tail')
    try:
        reserve=publication_budget(d,extra_reserve=extra_reserve);check()
        reports=verify_panels(root)
        for before,after in (('pre_full_baseline.json','post_full_baseline.json'),('post_full_baseline.json','post_worker_baseline.json')):
            require_baseline(read(d/before),read(d/after))
        current,_=capture_baseline(root);require_baseline(read(d/'pre_full_baseline.json'),current)
        inputs=read(d/'input_gate.json')
        if hashes([Path(p) for p in inputs['input_hashes']])!=inputs['input_hashes'] or hashes(source_paths(root))!=read(d/'source_gate.json'):
            raise ValueError('Final current input/source identities changed')
        aggregate=aggregate_reports(reports);check()
        state=read(d/'budget.json');actual=max(reserve,accounting())
        state.update(elapsed_seconds=actual,complete=True,status='complete');publish_json(d/'budget.json',state);check()
        row.update(complete=True,training_complete=True,owner_exit_verified=True,coordinator_exit_verified=True,
            status='complete',assessment='description_only',aggregate=aggregate,elapsed_seconds=actual,
            causal_claim=False,ppo_gain_claim=False,resume_authorized=False)
        publish_json(r/'summary.json',row);check()
        return dict(complete=True,elapsed_seconds=actual,panels=3)
    except BaseException as exc:
        failed=failure_summary(f'{type(exc).__name__}: {exc}',panels=3)
        publish_json(r/'summary.json',failed)
        state=read(d/'budget.json');state.update(elapsed_seconds=max(state['elapsed_seconds'],accounting()),complete=False,status='failed')
        publish_json(d/'budget.json',state)
        raise

def handshake(d,prefix,token,supervisor):
    identity=d/f'{prefix}_identity.json';ack=d/f'{prefix}_ack.json'
    publish_json(identity,dict(pid=os.getpid(),launcher_pid=os.getppid(),supervisor_pid=supervisor,token=token))
    until=time.monotonic()+30
    while not ack.exists() and time.monotonic()<until:time.sleep(.05)
    if not ack.exists() or read(ack)!=dict(token=token,pid=os.getpid()):raise RuntimeError('Nonce ACK not bound to actual job')

def launch_owned(root,*,prefix,args,timeout,logdir):
    d=diagnostics(root);token=uuid.uuid4().hex
    with (logdir/f'{prefix}_stdout.log').open('x',encoding='utf-8') as out,(logdir/f'{prefix}_stderr.log').open('x',encoding='utf-8') as err:
        child=subprocess.Popen([sys.executable,'-B','-u','-m','experiments.ppo_update_attribution.lifecycle',
            '--mode',prefix,'--token',token,'--supervisor',str(os.getpid()),*args],cwd=root,stdout=out,stderr=err)
        print(json.dumps(dict(event=prefix+'_started',supervisor_pid=os.getpid(),launcher_pid=child.pid,token=token)),flush=True)
        info=wait_owned_worker(child,d/f'{prefix}_identity.json',d/f'{prefix}_ack.json',token=token,timeout=timeout)
    return info

def worker(root):
    d=diagnostics(root);r=Path(root)/'results'/RUN;panels=0;cfg=ExperimentConfig.load(root/'configs/train_day_v2.yaml')
    reserve=read(d/'budget.json')['reserve_seconds'];stop=lambda:elapsed(d)>=LIMIT-reserve
    summary=failure_summary('Worker not completed',panels=0)
    try:
        with RunLock(r):
            configure_determinism();torch.set_num_threads(2)
            parent,schema,_=load_frozen_parent(cfg,cfg.checkpoints_dir/'best_validation.pt',PARENT_SHA,'cuda')
            train=load_day_instances(cfg.processed_dir,'train');ids=read(d/'input_gate.json')['training_ids'];mapping={x.instance_id:x for x in train}
            days=[mapping[x] for x in ids]
            if json_native(panel_plan(days))!=read(d/'input_gate.json')['panels']:raise ValueError('Frozen panel input mismatch')
            protocol=dict(seed=SEED,parent_sha256=PARENT_SHA,training_ids=ids,panels=panel_plan(days),states=EXPECTED_STATES,
                gamma=1,lambda_=1,BC_loss=0,epochs=4,minibatch_size=32,target_kl=.02,KL_trigger=.03,
                max_day_abs_projection_share_flag=.60,cancellation_ratio_flag=.25,no_holdout_evaluation=True)
            publish_json(r/'protocol.json',protocol)
            for index in range(3):
                row=run_panel(parent,days,schema,panel_index=index,stop=stop,checkpoint_dir=root/'checkpoints'/RUN)
                write_panel(r/f'panel-{index}.json',row);panels+=1
                print(json.dumps(dict(event='panel_committed',panel=index,states=row['states_completed'])),flush=True)
            summary=dict(status='worker_complete',complete=False,training_complete=True,panels_completed=panels,
                states_completed=3840,safety_verified=False,formal_data_modified=False,resume_authorized=False,
                report_seals=[dict(panel=i,sha256=sha(r/f'panel-{i}.json')) for i in range(3)])
        publish_json(r/'summary.json',summary);return 0
    except BaseException as exc:
        publish_json(r/'summary.json',failure_summary(f'{type(exc).__name__}: {exc}',panels=panels));raise

def main(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=('targeted','targeted_final','full','worker','targeted-launch','targeted-final-launch'),required=True)
    parser.add_argument('--token');parser.add_argument('--supervisor',type=int);args=parser.parse_args(argv)
    root=Path(__file__).resolve().parents[2];d=diagnostics(root)
    if args.mode in ('targeted-launch','targeted-final-launch'):
        prefix='targeted_final' if args.mode=='targeted-final-launch' else 'targeted'
        source=hashes(source_paths(root));info=launch_owned(root,prefix=prefix,args=[],timeout=min(3600,LIMIT-elapsed(d)-1800),logdir=d)
        after=hashes(source_paths(root));publish_json(d/'targeted_gate.json',dict(**info,source_hashes=source,source_after=after))
        require_clean_exit(info)
        if source!=after:raise ValueError('Source changed during targeted tests')
        return 0
    handshake(d,args.mode,args.token,args.supervisor)
    if args.mode in ('targeted','targeted_final','full'):
        import pytest
        files=[str(p.relative_to(root)) for p in source_paths(root) if p.parent==root/'tests/day'] if args.mode.startswith('targeted') else ['tests']
        return pytest.main([*files,'-q','--basetemp='+str(d/(args.mode+'_tmp')),'-p','no:cacheprovider'])
    return worker(root)

if __name__=='__main__':raise SystemExit(main())
