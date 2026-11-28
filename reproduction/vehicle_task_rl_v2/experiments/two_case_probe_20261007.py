"""Fresh exposure-matched single/single/joint four-task PPO diagnostic.

No formal source/data edits, teacher gradients, resume, or automatic scale-up.
Four optimizer calls commit as one matched round or all three arms roll back.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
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
from experiments.single_case_probe_20261006 import load_bank, validate_start_state, decision_trace
from experiments.count_aware_probe_20261007 import BANK_HASH, INITIAL_HASH, REFERENCES_HASH
from experiments.tiny_overfit_probe_20261006 import SEED, new_env, rollout, evaluate, make_ppo, file_hashes
from vehicle_task_rl.algorithms.ppo import RolloutBuffer
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.graph.state_graph import build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from vehicle_task_rl.synthetic.budget import RunBudget
from vehicle_task_rl.training.day_entrypoint import RunLock
from vehicle_task_rl.training.teachers import replay_schedule
from vehicle_task_rl.training.trainer import load_feature_schema

RUN = 'two_case_probe_20261007'
LIMIT = 7200
MAX_ROUNDS = 500
NAMES = ('single0', 'single1', 'joint')


class GuardedRunLock(RunLock):
    """Local closure guard; never patch or bypass the protected lock helper."""
    def __exit__(self, *args):
        release_error = reconciliation_error = None
        try:
            super().__exit__(*args)
        except BaseException as error:
            release_error = error
            # One owner-checked retry only; malformed/foreign locks are never deleted.
            try:
                super().__exit__(*args)
            except BaseException:
                pass
        summary_path = self.root / 'summary.json'
        try:
            # Include previous terminal publication and owner-specific lock release.
            if hasattr(self, 'budget'):
                self.budget.state['elapsed_seconds'] = max(self.budget.elapsed_seconds(),
                    max(0., time.time() - self.budget_started))
                self.budget.state['session_start_utc'] = None
                self.budget._write()
            if summary_path.is_file():
                summary = json.loads(summary_path.read_text(encoding='utf-8'))
                if release_error is not None:
                    summary.update(complete=False, lock_cleanup_error=f'{type(release_error).__name__}: {release_error}',
                        lock_remaining=self.path.exists(), assessment='lock_cleanup_failed')
                    if args[1] is None:
                        summary['status'] = 'lock_cleanup_failed'
                if hasattr(self, 'budget'):
                    summary['elapsed_seconds'] = self.budget.elapsed_seconds()
                    summary['terminal_accounting_boundary'] = 'after main publication and owner-specific lock release'
                    if self.budget.expired():
                        summary.update(complete=False, status='closure_budget_exceeded', assessment='partial')
                atomic_json(summary_path, summary)
        except BaseException as error:
            reconciliation_error = error
        # An active body exception always wins over cleanup/publication exceptions.
        if args[1] is None:
            if release_error is not None:
                raise release_error
            if reconciliation_error is not None:
                raise reconciliation_error
        return False


def round_schedule(round_index):
    if type(round_index) is not int or round_index < 1:
        raise ValueError('Round must be a positive integer')
    first = (round_index - 1) % 2
    joint = tuple((first + i) % 2 for i in range(18))
    return {'single0': [(0,) * 9], 'single1': [(1,) * 9],
            'joint': [joint[:9], joint[9:]]}


def collect_batch(model, bank, schema, indices, round_index, counters, should_stop=lambda: False):
    if (len(bank) != 2 or any(d.n_tasks != 4 or d.split != DatasetSplit.TRAIN for d in bank)
            or len({d.instance_id for d in bank}) != 2 or len(indices) != 9
            or any(type(i) is not int or i not in (0, 1) for i in indices)):
        raise ValueError('Batch requires nine complete days from two distinct four-task train cases')
    buffer, rows = RolloutBuffer(), []
    model.eval()
    for i in indices:
        # Shared per-case ordinal seeds; policy changes, never reuse old trajectories.
        torch.manual_seed(SEED + 100 * round_index + 10 * i + counters[i])
        rows.append(rollout(model, bank[i], schema, deterministic=False, buffer=buffer,
                            should_stop=should_stop))
        counters[i] += 1
    if len(buffer) != 36 or sum(e.done for e in buffer.entries) != 9:
        raise ValueError('Batch lacks nine full days /36 transitions')
    buffer.finish(gamma=1., gae_lambda=.95)
    return buffer, rows


def make_arms(parent, schema, should_stop=lambda: False):
    arms = {}
    for name in NAMES:
        model = copy.deepcopy(parent)
        optimizer, ppo = make_ppo(model, schema, should_stop)
        arms[name] = {'model': model, 'optimizer': optimizer, 'ppo': ppo}
    return arms


def run_round(arms, bank, schema, round_index, should_stop=lambda: False):
    saved = {n: (copy.deepcopy(a['model'].state_dict()), copy.deepcopy(a['optimizer'].state_dict()),
                 a['model'].training) for n, a in arms.items()}
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            result = {}
            for name in NAMES:
                arm, counters, batches = arms[name], [0, 0], []
                for number, indices in enumerate(round_schedule(round_index)[name]):
                    if should_stop():
                        raise TimeoutError('Matched round deadline')
                    buffer, rows = collect_batch(arm['model'], bank, schema, indices,
                        round_index, counters, should_stop)
                    torch.manual_seed(SEED + 1000000 + 2 * round_index + number)
                    arm['model'].train()
                    stats = arm['ppo'].update(buffer)
                    if should_stop():
                        raise TimeoutError('Discard incomplete matched optimization')
                    if (stats['optimized_transitions'] <= 0 or stats['optimization_coverage'] != 1
                            or stats['full_buffer_diagnostics_complete'] != 1
                            or any(not math.isfinite(float(v)) for v in stats.values())
                            or any(not torch.isfinite(t).all() for t in arm['model'].state_dict().values())):
                        raise ValueError('Incomplete/nonfinite PPO optimization')
                    batches.append({**stats, 'rollout_transitions': len(buffer),
                        'case_indices': list(indices), 'actions': [r['actions'] for r in rows],
                        'sampled_mean_tardiness': float(np.mean([r['total_tardiness'] for r in rows]))})
                result[name] = {'case_complete_days': counters, 'ppo_updates': len(batches),
                    'sampled_complete_days': sum(counters), 'batches': batches,
                    'rollout_transitions': 36 * len(batches),
                    'optimized_transitions': sum(b['optimized_transitions'] for b in batches),
                    'unique_optimized_transitions': sum(b['unique_optimized_transitions'] for b in batches),
                    'ppo_minibatches': sum(b['ppo_minibatches'] for b in batches),
                    'optimization_coverage': min(b['optimization_coverage'] for b in batches),
                    'kl_early_stops': sum(b['kl_early_stop'] for b in batches)}
            if [result[n]['case_complete_days'] for n in NAMES] != [[9, 0], [0, 9], [9, 9]]:
                raise ValueError('Unequal per-case exposure')
            if should_stop():
                raise TimeoutError('Matched round publication deadline')
            return result
    except BaseException as error:
        for name, arm in arms.items():
            weights, optimizer, training = saved[name]
            arm['model'].load_state_dict(weights, strict=True)
            arm['optimizer'].load_state_dict(optimizer)
            arm['optimizer'].zero_grad(set_to_none=True)
            arm['model'].train(training)
        if isinstance(error, TimeoutError):
            return None
        raise


def assess(reports, history, *, complete, safety):
    if not safety:
        return 'safety_failed'
    if not complete:
        return 'partial'
    def learned(name, cases):
        return (len(history) >= 5 and all(
            all(row[name][i] <= (31, 34)[i] * 1.05 for i in cases) for row in history[-5:])
            and all(reports[name]['final_traces'][i]['exact_policy_expected_tardiness']
                    <= (31, 34)[i] * 1.05 for i in cases)
            and all(reports[name]['final']['days'][i]['total_tardiness']
                    <= (31, 34)[i] * 1.05 for i in cases))
    if learned('joint', (0, 1)):
        return 'joint_learning_supported_single_seed'
    if learned('single0', (0,)) and learned('single1', (1,)):
        return 'joint_difficulty_supported_in_this_setting'
    return 'inconclusive_single_case_not_learned'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    results, checkpoints, snapshots = [root / f / RUN for f in ('results', 'checkpoints', 'snapshots')]
    for folder in (results, checkpoints, snapshots):
        if folder.resolve() != folder.absolute() or not folder.resolve().is_relative_to(root):
            raise ValueError('Output alias/project escape')
    check_fresh(results, checkpoints, snapshots=snapshots)
    with GuardedRunLock(results) as lock:
        check_fresh(results, checkpoints, snapshots=snapshots)
        budget = RunBudget(results / 'budget.json', LIMIT)
        budget.begin_session()
        lock.budget, lock.budget_started = budget, budget.state['session_start_utc']
        started, reserve = time.monotonic(), 1200.
        stop_work = lambda: budget.elapsed_seconds() >= LIMIT - reserve
        stop_closure = lambda: budget.elapsed_seconds() >= LIMIT - reserve / 2
        own = [Path(__file__), root / 'tests/day/test_two_case_probe.py']
        protected_cfg = {**FORMAL_CONFIG, 'project_root': str(root)}

        def prior_paths():
            runs = ('critic_warmup_probe_20261006', 'tiny_overfit_probe_20261006',
                    'single_case_probe_20261006', 'count_aware_probe_20261007')
            paths = [p for r in runs for f in ('results', 'checkpoints', 'diagnostics', 'snapshots')
                     for p in (root / f / r).rglob('*') if p.is_file()]
            return paths + [root / 'experiments' / f'{r}.py' for r in runs[1:]] + [
                root / 'tests/day' / f'test_{n}_probe.py' for n in ('tiny_overfit', 'single_case', 'count_aware')]

        def log(event, **fields):
            row = {'event': event, 'time_utc': time.time(), 'elapsed_seconds': budget.elapsed_seconds(), **fields}
            with (results / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)

        before = prior_before = own_before = primary_error = None
        summary = {'run': RUN, 'status': 'running', 'complete': False, 'safety_verified': False,
            'formal_data_modified': None, 'convergence_claim': False, 'generalization_claim': False,
            'BC_epochs': 0, 'resume_authorized': False, 'seed': SEED, 'max_matched_rounds': MAX_ROUNDS,
            'limit_seconds': LIMIT, 'matched_rounds_completed': 0,
            'primary_comparison': 'final model at identical per-case complete-day exposure',
            'confounds_disclosed': ['joint uses twice the updates of either isolated model',
                'mixed-buffer advantage normalization differs', 'one initialization seed'],
            'exact_reference': [31., 34.]}
        try:
            own_before = file_hashes(own)
            if len(own_before) != 2:
                raise ValueError('Missing diagnostic source/test file')
            log('startup', pid=os.getpid(), protocol='exposure-matched single0/single1/joint; PPO only')
            before = capture_identity(protected_cfg)
            prior_before = file_hashes(prior_paths())
            reserve = max(1200., 1.25 * (time.monotonic() - started) + 600.)
            snapshots.mkdir(parents=True, exist_ok=True)
            for path in own:
                shutil.copy2(path, snapshots / path.name)
            atomic_json(snapshots / 'source_before.json', own_before)
            atomic_json(snapshots / 'protected_before.json', before)
            atomic_json(snapshots / 'prior_before.json', prior_before)
            bank = load_bank(root / 'results/tiny_overfit_probe_20261006/tiny_days.json', BANK_HASH)[:2]
            if stop_work():
                raise TimeoutError('Insufficient work budget after audit')
            cfg = ExperimentConfig.load(root / 'configs/train_day_v2.yaml')
            schema, _, norm_hash = load_feature_schema(cfg.processed_dir / 'normalization.json')
            initial_path = root / 'checkpoints/tiny_overfit_probe_20261006/initial.pt'
            if sha(initial_path) != INITIAL_HASH:
                raise ValueError('Initial pointer changed')
            initial_state = load_probe_checkpoint(initial_path)
            validate_start_state(initial_state, norm_hash)
            if sha(initial_path) != INITIAL_HASH:
                raise ValueError('Initial pointer changed while loading')
            configure_determinism()
            torch.set_num_threads(1)
            torch.manual_seed(SEED)
            g = build_state_graph(bank[0], new_env().reset(bank[0]), schema, 5, action_time_features=True)
            parent = HeteroActorCritic(g.vehicle_x.shape[1], g.task_x.shape[1], 128, 2, 3).to(args.device)
            parent.load_state_dict(initial_state['model_state'], strict=True)
            arms = make_arms(parent, schema, stop_work)
            ref_path = root / 'results/tiny_overfit_probe_20261006/references.json'
            if sha(ref_path) != REFERENCES_HASH:
                raise ValueError('Reference identity changed')
            references = json.loads(ref_path.read_text(encoding='utf-8'))['exact']
            if len(references) != 6:
                raise ValueError('Reference count changed')
            for day, ref, cost in zip(bank, references, (31, 34)):
                actual = replay_schedule(day, ref['action_pairs'], env_factory=new_env)
                if (ref['instance_id'] != day.instance_id or ref['total_tardiness'] != cost
                        or actual.total_tardiness != cost):
                    raise ValueError('Reference replay differs')
            if sha(ref_path) != REFERENCES_HASH:
                raise ValueError('Reference changed during replay')

            def save(name, file, round_index, evaluation_only=False):
                arm = arms[name]
                save_probe_checkpoint(checkpoints / name / file, {
                    'run': RUN, 'arm': name, 'matched_round': round_index,
                    'ppo_updates': round_index * (2 if name == 'joint' else 1),
                    'model_state': arm['model'].state_dict(),
                    'optimizer_state': None if evaluation_only else arm['optimizer'].state_dict(),
                    'evaluation_only': evaluation_only, 'resume_authorized': False, 'seed': SEED,
                    'source_hashes': own_before, 'bank_hash': BANK_HASH, 'initial_pointer_hash': INITIAL_HASH,
                    'normalization_hash': norm_hash, 'reward_scale': REWARD_SCALE,
                    'limit_seconds': LIMIT, 'elapsed_seconds': budget.elapsed_seconds()})

            reports, best_states, best_rounds, totals, history = {}, {}, {}, {}, []
            for n, arm in arms.items():
                for day in bank:
                    graph = build_state_graph(day, new_env().reset(day), schema, 5,
                                              action_time_features=True).to(args.device)
                    with torch.no_grad():
                        if not all(torch.equal(a, b) for a, b in zip(parent(graph), arm['model'](graph))):
                            raise ValueError('Initial policy/value tensors differ from parent')
                initial = evaluate(arm['model'], bank, schema, samples=20, should_stop=stop_work)
                if [r['total_tardiness'] for r in initial['days']] != [212., 178.]:
                    raise ValueError('Approved initial greedy scores not reproduced')
                reports[n] = {'initial': initial, 'best_training': initial}
                best_states[n], best_rounds[n] = copy.deepcopy(arm['model'].state_dict()), 0
                totals[n] = {'case_complete_days': [0, 0], 'ppo_updates': 0, 'optimized_transitions': 0,
                             'unique_optimized_transitions': 0, 'ppo_minibatches': 0, 'kl_early_stops': 0}
                save(n, 'initial.pt', 0, True)
            # Runtime guard timings differ; compare decisions and policy samples, not clocks.
            for n in NAMES[1:]:
                for actual, expected in zip(reports[n]['initial']['days'], reports['single0']['initial']['days']):
                    if any(actual[k] != expected[k] for k in ('actions', 'stochastic_mean', 'stochastic_std')):
                        raise ValueError('Initial evaluations differ')
            log('starting_points_verified', initial=[r['total_tardiness'] for r in reports['single0']['initial']['days']],
                exact=[31, 34], reserve_seconds=reserve, work_cutoff_seconds=LIMIT-reserve)
            rounds = 0
            def target(n, evaluation):
                return evaluation['total_tardiness'] if n == 'joint' else evaluation['days'][int(n[-1])]['total_tardiness']
            while rounds < MAX_ROUNDS and not stop_work():
                row = run_round(arms, bank, schema, rounds + 1, stop_work)
                if row is None:
                    log('matched_round_rolled_back', next_round=rounds + 1)
                    break
                rounds += 1
                summary['matched_rounds_completed'] = rounds
                for n, stats in row.items():
                    for key in totals[n]:
                        if key == 'case_complete_days':
                            totals[n][key] = [a+b for a, b in zip(totals[n][key], stats[key])]
                        else:
                            totals[n][key] += int(stats[key])
                log('matched_ppo_round', round=rounds, arms=row)
                if rounds % 25 == 0:
                    try:
                        evaluations = {n: evaluate(a['model'], bank, schema, should_stop=stop_work)
                                       for n, a in arms.items()}
                    except TimeoutError:
                        log('evaluation_discarded_at_deadline', round=rounds)
                        break
                    scores = {n: [r['total_tardiness'] for r in e['days']] for n, e in evaluations.items()}
                    history.append(scores)
                    for n, e in evaluations.items():
                        if target(n, e) < target(n, reports[n]['best_training']):
                            reports[n]['best_training'] = e
                            best_states[n], best_rounds[n] = copy.deepcopy(arms[n]['model'].state_dict()), rounds
                        save(n, 'latest.pt', rounds)
                    atomic_json(results / 'round_commit.json', {'round': rounds,
                        'pointers': {n: sha(checkpoints / n / 'latest.pt') for n in NAMES}})
                    log('greedy_evaluation', round=rounds, per_case=scores, best_rounds=best_rounds)
            for n, arm in arms.items():
                model = arm['model']
                final = evaluate(model, bank, schema, samples=20, should_stop=stop_closure)
                if target(n, final) < target(n, reports[n]['best_training']):
                    best_states[n], best_rounds[n] = copy.deepcopy(model.state_dict()), rounds
                reports[n]['final'] = final
                reports[n]['final_traces'] = [decision_trace(model, d, schema, stop_closure) for d in bank]
                save(n, 'latest.pt', rounds)
                model.load_state_dict(best_states[n], strict=True)
                reports[n]['best_training'] = evaluate(model, bank, schema, samples=20, should_stop=stop_closure)
                reports[n]['best_traces'] = [decision_trace(model, d, schema, stop_closure) for d in bank]
                reports[n]['best_round'], reports[n]['optimization'] = best_rounds[n], totals[n]
                save(n, 'best_training.pt', best_rounds[n], True)
                loaded = load_probe_checkpoint(checkpoints / n / 'best_training.pt')
                if any(not torch.equal(t.to(best_states[n][k].device), best_states[n][k])
                       for k, t in loaded['model_state'].items()):
                    raise ValueError('Published best differs')
            atomic_json(results / 'round_commit.json', {'round': rounds,
                'pointers': {n: sha(checkpoints / n / 'latest.pt') for n in NAMES}})
            summary.update(status='matched_round_limit' if rounds == MAX_ROUNDS else 'partial_time_limit',
                complete=rounds == MAX_ROUNDS, arms=reports, evaluation_history=history, evaluations_complete=True)
            log('training_finished', matched_rounds=rounds, final={n: r['final']['total_tardiness'] for n, r in reports.items()})
        except BaseException as error:
            primary_error = error
            summary.update(status='failed', complete=False, error=f'{type(error).__name__}: {error}')
            raise
        finally:
            safety_error = closure_error = None
            closure_errors = []
            try:
                try:
                    after = capture_identity(protected_cfg)
                    prior_after, own_after = file_hashes(prior_paths()), file_hashes(own)
                    atomic_json(snapshots / 'source_after.json', own_after)
                    if before is None or prior_before is None or own_before is None:
                        raise ValueError('Safety baseline unavailable')
                    if before != after or prior_before != prior_after or own_before != own_after:
                        raise ValueError('Protected/prior/source files changed')
                    atomic_json(results / 'safety_audit.json', {'unchanged': True,
                        'protected_manifest_files': 1321, 'formal_source_files': 154,
                        'parent_manifest_files': 21, 'frozen_data_files': 2223,
                        'old_formal_artifacts': len(before['old_artifacts']), 'prior_probe_files': len(prior_after),
                        'frozen_data_hash': after['data_hash'], 'source_after_sha256': sha(snapshots / 'source_after.json')})
                    summary.update(safety_verified=True, formal_data_modified=False)
                except BaseException as error:
                    safety_error = error
                    summary.update(complete=False, safety_verified=False, formal_data_modified=None,
                        safety_error=f'{type(error).__name__}: {error}')
                    if primary_error is None:
                        summary['status'] = 'safety_failed'
                    atomic_json(results / 'safety_audit.json', {'unchanged': False, 'error': summary['safety_error']})
                if 'arms' in summary:
                    summary['assessment'] = assess(summary['arms'], summary['evaluation_history'],
                        complete=summary['complete'], safety=summary['safety_verified'])
                atomic_json(results / 'summary.json', summary)
                log('closure_checks', status=summary['status'], safety_verified=summary['safety_verified'])
            except BaseException as error:
                closure_error = error
                closure_errors.append(f'{type(error).__name__}: {error}')
                summary['complete'] = False
                if primary_error is None:
                    summary['status'] = 'closure_failed'
            finally:
                try:
                    budget.close_session()
                except BaseException as error:
                    closure_error = closure_error or error
                    closure_errors.append(f'{type(error).__name__}: {error}')
                    summary.update(status='closure_failed', complete=False)
            summary['elapsed_seconds'] = budget.elapsed_seconds()
            if closure_errors:
                summary.update(closure_errors=closure_errors, assessment='closure_failed')
            if budget.expired():
                summary.update(status='closure_budget_exceeded', complete=False, assessment='partial')
            try:
                atomic_json(results / 'summary.json', summary)
            except BaseException as error:
                closure_error = closure_error or error
            if primary_error is None:
                if safety_error is not None:
                    raise safety_error
                if closure_error is not None:
                    raise closure_error
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
