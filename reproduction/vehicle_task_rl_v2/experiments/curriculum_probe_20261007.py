"""Fresh order-only curriculum versus shuffled-batch PPO comparison.

The same six frozen train cases and batch multiset enter both arms. Partial
prefixes have different exposure and cannot support an order-effect claim.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
from collections import Counter
import copy
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from experiments.critic_probe.runner import (atomic_json, capture_identity, check_fresh,
    load_probe_checkpoint, save_probe_checkpoint)
from experiments.critic_probe.trajectory import configure_determinism, sha, REWARD_SCALE
from experiments.critic_warmup_probe import FORMAL_CONFIG
from experiments.count_aware_probe_20261007 import BANK_HASH, INITIAL_HASH, REFERENCES_HASH
from experiments.single_case_probe_20261006 import load_bank, validate_start_state, decision_trace
from experiments.tiny_overfit_probe_20261006 import (SEED, new_env, rollout, evaluate,
    make_ppo, file_hashes)
from experiments.two_case_probe_20261007 import GuardedRunLock
from vehicle_task_rl.algorithms.ppo import RolloutBuffer
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.graph.state_graph import build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from vehicle_task_rl.synthetic.budget import RunBudget
from vehicle_task_rl.training.teachers import replay_schedule
from vehicle_task_rl.training.trainer import load_feature_schema

RUN = 'curriculum_probe_20261007'
LIMIT = 7200
STAGE_BATCHES = 80
NAMES = ('curriculum', 'mixed')
SIZES = (4,4,6,6,8,8)
EXACT = (31.,34.,72.,79.,167.,159.)


def build_plans():
    if STAGE_BATCHES < 8 or STAGE_BATCHES % 8:
        raise ValueError('Stages must be multiples of eight for balanced revisits')
    batches, group_ordinals = [], [0,0,0]
    for stage in range(3):
        for number in range(STAGE_BATCHES):
            group = stage
            if stage == 1 and number % 4 == 3:
                group = 0
            elif stage == 2 and number % 4 == 3:
                group = (number // 4) % 2
            count = 72 // (4,6,8)[group]
            first = group_ordinals[group] % 2
            batches.append(tuple(2*group+(first+i)%2 for i in range(count)))
            group_ordinals[group] += 1
    permutation = np.random.default_rng(SEED+7707).permutation(len(batches))
    mixed = [batches[int(i)] for i in permutation]
    if Counter(batches) != Counter(mixed):
        raise ValueError('Batch multiset changed')
    return {'curriculum':batches, 'mixed':mixed}


def validate_optimization(stats, model, states):
    required = ('optimized_transitions','unique_optimized_transitions','optimization_coverage',
        'full_buffer_diagnostics_complete','kl_early_stop','kl_trigger_batch','ppo_minibatches','epochs_completed')
    if any(k not in stats for k in required) or any(not math.isfinite(float(v)) for v in stats.values()):
        raise ValueError('Missing/nonfinite optimization diagnostics')
    unique, optimized = stats['unique_optimized_transitions'], stats['optimized_transitions']
    minibatches_per_epoch=math.ceil(states/32)
    steps=stats['ppo_minibatches']
    complete_epochs,partial_steps=divmod(int(steps),minibatches_per_epoch)
    expected_optimized=complete_epochs*states+partial_steps*32
    valid_stop=(stats['kl_early_stop']==1 and stats['kl_trigger_batch']==steps+1
                and 1<=steps<4*minibatches_per_epoch
                and stats['epochs_completed']==complete_epochs)
    valid_full=(stats['kl_early_stop']==0 and stats['kl_trigger_batch']==0
                and steps==4*minibatches_per_epoch and stats['epochs_completed']==4)
    if (not 0 < unique <= states or not unique <= optimized <= 4*states
            or not math.isclose(stats['optimization_coverage'],unique/states,abs_tol=1e-12)
            or stats['full_buffer_diagnostics_complete'] != 1 or stats['ppo_minibatches'] < 1
            or steps!=int(steps) or optimized!=expected_optimized or not (valid_stop or valid_full)
            or any(not torch.isfinite(t).all() for t in model.state_dict().values())):
        raise ValueError('Incomplete/nonfinite optimization without a valid KL stop')


def collect_batch(model, bank, schema, indices, counters, should_stop=lambda: False):
    if (len(bank) != 6 or tuple(d.n_tasks for d in bank) != SIZES
            or len({d.instance_id for d in bank}) != 6
            or any(d.split != DatasetSplit.TRAIN for d in bank)
            or len(counters) != 6 or any(type(i) is not int or not 0 <= i < 6 for i in indices)
            or sum(SIZES[i] for i in indices) != 72):
        raise ValueError('Batch must contain 72 states from complete frozen training days')
    model.eval()
    buffer, rows = RolloutBuffer(), []
    for i in indices:
        # Same case/ordinal seed in both arms; no reuse of stale trajectories.
        torch.manual_seed(SEED+200000+100000*i+counters[i])
        rows.append(rollout(model,bank[i],schema,deterministic=False,buffer=buffer,should_stop=should_stop))
        counters[i] += 1
    if len(buffer) != 72 or sum(e.done for e in buffer.entries) != len(indices):
        raise ValueError('Incomplete daily rollout')
    buffer.finish(gamma=1.,gae_lambda=.95)
    return buffer,rows


def make_arms(parent, schema, should_stop=lambda: False):
    arms={}
    for name in NAMES:
        model=copy.deepcopy(parent)
        optimizer,ppo=make_ppo(model,schema,should_stop)
        arms[name]={'model':model,'optimizer':optimizer,'ppo':ppo,'case_complete_days':[0]*6}
    return arms


def run_pair(arms,bank,schema,plans,index,should_stop=lambda:False):
    saved={n:(copy.deepcopy(a['model'].state_dict()),copy.deepcopy(a['optimizer'].state_dict()),
              list(a['case_complete_days']),a['model'].training) for n,a in arms.items()}
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            result={}
            for n in NAMES:
                if should_stop():
                    raise TimeoutError('Pair deadline before sampling')
                arm=arms[n]; indices=plans[n][index]
                buffer,rows=collect_batch(arm['model'],bank,schema,indices,arm['case_complete_days'],should_stop)
                torch.manual_seed(SEED+300000+index)
                arm['model'].train()
                stats=arm['ppo'].update(buffer)
                if should_stop():
                    raise TimeoutError('Pair deadline after optimization')
                validate_optimization(stats,arm['model'],72)
                result[n]={**stats,'case_complete_days':[indices.count(i) for i in range(6)],
                    'rollout_transitions':72,'sampled_complete_days':len(rows),
                    'sampled_mean_tardiness':float(np.mean([r['total_tardiness'] for r in rows])),
                    'actions':[r['actions'] for r in rows]}
            if should_stop():
                raise TimeoutError('Pair deadline before commit')
            return result
    except BaseException as error:
        for n,a in arms.items():
            weights,optimizer,counters,training=saved[n]
            a['model'].load_state_dict(weights,strict=True)
            a['optimizer'].load_state_dict(optimizer)
            a['optimizer'].zero_grad(set_to_none=True)
            a['case_complete_days']=counters
            a['model'].train(training)
        if isinstance(error,TimeoutError):
            return None
        raise


def assess(*,complete,safety,totals):
    if not safety:
        return 'safety_failed'
    if not complete:
        return 'partial_no_order_conclusion'
    if totals['curriculum'] < totals['mixed']:
        return 'curriculum_lower_tardiness_single_seed'
    if totals['mixed'] < totals['curriculum']:
        return 'mixed_lower_tardiness_single_seed'
    return 'tie_single_seed'


def require_previous_terminal(root):
    previous=Path(root)/'results/two_case_probe_20261007'
    summary=json.loads((previous/'summary.json').read_text(encoding='utf-8'))
    budget=json.loads((previous/'budget.json').read_text(encoding='utf-8'))
    if (summary.get('status') not in ('failed','matched_round_limit','partial_time_limit')
            or not summary.get('safety_verified') or (previous/'run.lock').exists()
            or budget.get('session_start_utc') is not None
            or not 0 <= budget['elapsed_seconds'] <= budget['limit_seconds']):
        raise ValueError('Previous diagnostic is not safely terminal; do not overlap runs')


def publish_pair(results,checkpoints,states,pairs,phase):
    """Only a single manifest advances; earlier immutable pointer files survive."""
    if phase not in ('initial','pair','final') or type(pairs) is not int or pairs<0 or set(states)!=set(NAMES):
        raise ValueError('Invalid paired checkpoint publication')
    references={}
    for name in NAMES:
        state=states[name]
        if state['run']!=RUN or state['arm']!=name or state['pairs_completed']!=pairs:
            raise ValueError('Checkpoint pair metadata differs')
        file=f'{phase}-{pairs:04d}.pt'
        path=Path(checkpoints)/name/file
        if path.exists():
            raise ValueError('Immutable paired checkpoint already exists')
        save_probe_checkpoint(path,state)
        references[name]={'file':file,'sha256':sha(path)}
    atomic_json(Path(results)/'pair_commit.json',{'phase':phase,'pairs_completed':pairs,'pointers':references})


def load_committed_pair(results,checkpoints):
    manifest=json.loads((Path(results)/'pair_commit.json').read_text(encoding='utf-8'))
    phase,pairs=manifest['phase'],manifest['pairs_completed']
    if phase not in ('initial','pair','final') or type(pairs) is not int or pairs<0 or set(manifest['pointers'])!=set(NAMES):
        raise ValueError('Invalid paired checkpoint manifest')
    states={}
    for name in NAMES:
        row=manifest['pointers'][name]
        if row['file']!=f'{phase}-{pairs:04d}.pt':
            raise ValueError('Invalid paired checkpoint reference')
        path=Path(checkpoints)/name/row['file']
        if sha(path)!=row['sha256']:
            raise ValueError('Paired checkpoint pointer changed')
        state=load_probe_checkpoint(path)
        if (sha(path)!=row['sha256'] or state['run']!=RUN or state['arm']!=name
                or state['pairs_completed']!=pairs):
            raise ValueError('Paired checkpoint identity changed')
        states[name]=state
    return states


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args=parser.parse_args(argv)
    root=Path(__file__).resolve().parents[1]
    outputs=[root/f/RUN for f in ('results','checkpoints','snapshots')]
    results,checkpoints,snapshots=outputs
    for folder in outputs:
        if folder.resolve()!=folder.absolute() or not folder.resolve().is_relative_to(root):
            raise ValueError('Output alias/project escape')
    require_previous_terminal(root)
    check_fresh(results,checkpoints,snapshots=snapshots)
    with GuardedRunLock(results) as lock:
        require_previous_terminal(root)
        check_fresh(results,checkpoints,snapshots=snapshots)
        budget=RunBudget(results/'budget.json',LIMIT); budget.begin_session()
        lock.budget,lock.budget_started=budget,budget.state['session_start_utc']
        started,reserve=time.monotonic(),1200.
        stop_work=lambda:budget.elapsed_seconds() >= LIMIT-reserve
        stop_closure=lambda:budget.elapsed_seconds() >= LIMIT-reserve/2
        own=[Path(__file__),root/'tests/day/test_curriculum_probe.py']
        protected_cfg={**FORMAL_CONFIG,'project_root':str(root)}
        before=prior_before=own_before=primary_error=None
        plans=build_plans()
        target=len(plans['curriculum'])
        summary={'run':RUN,'status':'running','complete':False,'safety_verified':False,
            'pairs_completed':0,'target_pairs':target,'limit_seconds':LIMIT,'BC_epochs':0,
            'convergence_claim':False,'generalization_claim':False,'resume_authorized':False,
            'seed':SEED,'comparison_basis':'equal final complete-day exposure; batch order only',
            'exact_reference':EXACT,'formal_data_modified':None,
            'limitations':['one initialization seed','train-case diagnostic, not held-out generalization',
                'KL stopping may change actual optimization participation',
                'partial prefixes have unequal case exposure; no order-effect conclusion',
                'six/eight-task stochastic policy is sampled, not full-tree exact expectation'],
            'previous_run_status':'failed diagnostic; 250 committed rounds are partial evidence only'}

        def prior_paths():
            runs=('critic_warmup_probe_20261006','tiny_overfit_probe_20261006',
                'single_case_probe_20261006','count_aware_probe_20261007','two_case_probe_20261007')
            files=[p for r in runs for f in ('results','checkpoints','diagnostics','snapshots')
                   for p in (root/f/r).rglob('*') if p.is_file()]
            return files+[root/'experiments'/f'{r}.py' for r in runs[1:]]+[
                root/'tests/day'/f'test_{n}_probe.py' for n in ('tiny_overfit','single_case','count_aware','two_case')]

        def log(event,**fields):
            row={'event':event,'time_utc':time.time(),'elapsed_seconds':budget.elapsed_seconds(),**fields}
            payload=json.dumps(row,ensure_ascii=False,allow_nan=False)
            with (results/'metrics.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(payload+'\n')
            print(payload,flush=True)

        try:
            own_before=file_hashes(own)
            if len(own_before)!=2:
                raise ValueError('Missing source/test identity')
            log('startup',pid=os.getpid(),protocol='same frozen batch multiset; curriculum versus shuffled order')
            before=capture_identity(protected_cfg); prior_before=file_hashes(prior_paths())
            reserve=max(1200.,1.25*(time.monotonic()-started)+600.)
            snapshots.mkdir(parents=True,exist_ok=True)
            for path in own:
                shutil.copy2(path,snapshots/path.name)
            atomic_json(snapshots/'source_before.json',own_before)
            atomic_json(snapshots/'protected_before.json',before)
            atomic_json(snapshots/'prior_before.json',prior_before)
            atomic_json(results/'schedule.json',{'plans':plans,'sha256_basis':'JSON batch multiset stored before any optimization',
                'per_arm_case_complete_days':[sum(b.count(i) for b in plans['curriculum']) for i in range(6)]})
            if stop_work():
                raise TimeoutError('Insufficient work budget after protection audit')
            bank=load_bank(root/'results/tiny_overfit_probe_20261006/tiny_days.json',BANK_HASH)
            cfg=ExperimentConfig.load(root/'configs/train_day_v2.yaml')
            schema,_,norm_hash=load_feature_schema(cfg.processed_dir/'normalization.json')
            initial_path=root/'checkpoints/tiny_overfit_probe_20261006/initial.pt'
            if sha(initial_path)!=INITIAL_HASH:
                raise ValueError('Approved random initial pointer changed')
            state=load_probe_checkpoint(initial_path); validate_start_state(state,norm_hash)
            if sha(initial_path)!=INITIAL_HASH:
                raise ValueError('Initial pointer changed while loading')
            configure_determinism(); torch.set_num_threads(1); torch.manual_seed(SEED)
            graph=build_state_graph(bank[0],new_env().reset(bank[0]),schema,5,action_time_features=True)
            parent=HeteroActorCritic(graph.vehicle_x.shape[1],graph.task_x.shape[1],128,2,3).to(args.device)
            parent.load_state_dict(state['model_state'],strict=True)
            arms=make_arms(parent,schema,stop_work)
            ref_path=root/'results/tiny_overfit_probe_20261006/references.json'
            if sha(ref_path)!=REFERENCES_HASH:
                raise ValueError('Frozen reference identity changed')
            refs=json.loads(ref_path.read_text(encoding='utf-8'))['exact']
            if len(refs)!=6:
                raise ValueError('Frozen reference count changed')
            for day,ref,cost in zip(bank,refs,EXACT):
                replay=replay_schedule(day,ref['action_pairs'],env_factory=new_env)
                if (ref['instance_id']!=day.instance_id or not ref['exact']
                        or replay.total_tardiness!=cost or ref['total_tardiness']!=cost
                        or ref['all_schedule_horizon_bound']>720):
                    raise ValueError('Reference replay/horizon differs')
            if sha(ref_path)!=REFERENCES_HASH:
                raise ValueError('Reference changed while replaying')
            initial=evaluate(parent,bank,schema,should_stop=stop_work)
            totals={n:{'ppo_updates':0,'optimized_transitions':0,'unique_optimized_transitions':0,
                'ppo_minibatches':0,'kl_early_stops':0,'partial_coverage_updates':0} for n in NAMES}
            history=[]

            def checkpoint_state(name,pairs,final=False):
                arm=arms[name]
                return {
                    'run':RUN,'arm':name,'pairs_completed':pairs,'ppo_updates':pairs,
                    'model_state':arm['model'].state_dict(),
                    'optimizer_state':None if final or pairs==0 else arm['optimizer'].state_dict(),
                    'evaluation_only':final or pairs==0,'resume_authorized':False,
                    'case_complete_days':arm['case_complete_days'],'source_hashes':own_before,
                    'bank_hash':BANK_HASH,'initial_pointer_hash':INITIAL_HASH,'normalization_hash':norm_hash,
                    'reward_scale':REWARD_SCALE,'seed':SEED,'elapsed_seconds':budget.elapsed_seconds(),
                    'schedule_sha256':sha(results/'schedule.json')}

            for n,a in arms.items():
                if any(not torch.equal(t,parent.state_dict()[k]) for k,t in a['model'].state_dict().items()):
                    raise ValueError('Initial model weights differ')
            publish_pair(results,checkpoints,{n:checkpoint_state(n,0) for n in NAMES},0,'initial')
            log('starting_points_verified',initial=[r['total_tardiness'] for r in initial['days']],
                target_pairs=target,reserve_seconds=reserve,work_cutoff_seconds=LIMIT-reserve,
                per_arm_case_complete_days=[sum(b.count(i) for b in plans['curriculum']) for i in range(6)])
            pairs=0
            while pairs<target and not stop_work():
                row=run_pair(arms,bank,schema,plans,pairs,stop_work)
                if row is None:
                    log('pair_rolled_back',next_pair=pairs+1)
                    break
                pairs+=1; summary['pairs_completed']=pairs
                for n,stats in row.items():
                    for key in ('optimized_transitions','unique_optimized_transitions','ppo_minibatches'):
                        totals[n][key]+=int(stats[key])
                    totals[n]['ppo_updates']+=1
                    totals[n]['kl_early_stops']+=int(stats['kl_early_stop'])
                    totals[n]['partial_coverage_updates']+=int(stats['optimization_coverage']<1)
                log('ppo_pair',pair=pairs,arms=row)
                if pairs%30==0 or pairs in (STAGE_BATCHES,2*STAGE_BATCHES,target):
                    try:
                        scores={n:evaluate(a['model'],bank,schema,should_stop=stop_work) for n,a in arms.items()}
                    except TimeoutError:
                        log('periodic_evaluation_discarded',pair=pairs)
                        break
                    history.append({'pair':pairs,'per_case':{n:[r['total_tardiness'] for r in e['days']] for n,e in scores.items()}})
                    publish_pair(results,checkpoints,{n:checkpoint_state(n,pairs) for n in NAMES},pairs,'pair')
                    log('greedy_evaluation',**history[-1])
            expected=[sum(b.count(i) for b in plans['curriculum']) for i in range(6)]
            if pairs==target and any(a['case_complete_days']!=expected for a in arms.values()):
                raise ValueError('Final exposure differs')
            reports={}
            for n,a in arms.items():
                final=evaluate(a['model'],bank,schema,samples=20,should_stop=stop_closure)
                traces=[decision_trace(a['model'],d,schema,stop_closure) for d in bank[:2]]
                reports[n]={'initial':initial,'final':final,'four_task_policy_traces':traces,
                    'per_case_greedy_gap':[r['total_tardiness']-c for r,c in zip(final['days'],EXACT)],
                    'case_complete_days':a['case_complete_days'],'optimization':totals[n]}
            publish_pair(results,checkpoints,{n:checkpoint_state(n,pairs,True) for n in NAMES},pairs,'final')
            loaded_pair=load_committed_pair(results,checkpoints)
            for n,a in arms.items():
                loaded=loaded_pair[n]
                if any(not torch.equal(t.to(args.device),a['model'].state_dict()[k]) for k,t in loaded['model_state'].items()):
                    raise ValueError('Published final checkpoint differs')
            summary.update(status='pair_limit' if pairs==target else 'partial_time_limit',
                complete=pairs==target,arms=reports,evaluation_history=history,evaluations_complete=True)
            log('comparison_finished',pairs_completed=pairs,final={n:r['final']['total_tardiness'] for n,r in reports.items()})
        except BaseException as error:
            primary_error=error
            summary.update(status='failed',complete=False,error=f'{type(error).__name__}: {error}')
            raise
        finally:
            closing_error=None
            try:
                after=capture_identity(protected_cfg)
                prior_after,own_after=file_hashes(prior_paths()),file_hashes(own)
                atomic_json(snapshots/'source_after.json',own_after)
                if before is None or prior_before is None or own_before is None:
                    raise ValueError('Safety baseline unavailable')
                if before!=after or prior_before!=prior_after or own_before!=own_after:
                    raise ValueError('Protected/prior/source identity changed')
                atomic_json(results/'safety_audit.json',{'unchanged':True,'formal_source_files':154,
                    'protected_manifest_files':1321,'parent_manifest_files':21,'frozen_data_files':2223,
                    'old_formal_artifacts':len(after['old_artifacts']),'prior_probe_files':len(prior_after),
                    'frozen_data_hash':after['data_hash'],'source_after_sha256':sha(snapshots/'source_after.json')})
                summary.update(safety_verified=True,formal_data_modified=False)
            except BaseException as error:
                closing_error=error
                summary.update(complete=False,safety_verified=False,formal_data_modified=None,
                    safety_error=f'{type(error).__name__}: {error}')
                if primary_error is None:
                    summary['status']='safety_failed'
            if 'arms' in summary:
                summary['assessment']=assess(complete=summary['complete'],safety=summary['safety_verified'],
                    totals={n:r['final']['total_tardiness'] for n,r in summary['arms'].items()})
            try:
                pending=dict(summary,complete=False,status='closing',assessment='pending_closure')
                atomic_json(results/'summary.json',pending)
                log('closure_checks',status='closing',safety_verified=summary['safety_verified'])
            except BaseException as error:
                closing_error=closing_error or error
                summary.update(complete=False,status='closure_failed',assessment='closure_failed',
                    closure_error=f'{type(error).__name__}: {error}')
            try:
                budget.close_session()
                summary['elapsed_seconds']=budget.elapsed_seconds()
                if budget.expired():
                    summary.update(complete=False,status='closure_budget_exceeded',assessment='partial_no_order_conclusion')
                atomic_json(results/'summary.json',summary)
            except BaseException as error:
                closing_error=closing_error or error
                summary.update(complete=False,status='closure_failed',assessment='closure_failed',
                    closure_error=f'{type(error).__name__}: {error}')
                # Even persistent terminal I/O failure leaves the durable state pending/failed.
                try:
                    atomic_json(results/'summary.json',summary)
                except BaseException:
                    pass
            if primary_error is None and closing_error is not None:
                raise closing_error
    return 0


if __name__=='__main__':
    raise SystemExit(main())
