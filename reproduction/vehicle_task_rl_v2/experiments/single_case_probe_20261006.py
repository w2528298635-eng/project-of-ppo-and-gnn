"""Fresh single-case PPO probe. Oracle decisions are evaluation only.

This is a controlled composition comparison against the frozen six-case
probe, not formal training or evidence of generalization.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import copy
from dataclasses import asdict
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
from experiments.tiny_overfit_probe_20261006 import (SEED, new_env, eligible,
    rollout, evaluate, make_ppo, exact_reference, file_hashes)
from vehicle_task_rl.algorithms.ppo import RolloutBuffer
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from vehicle_task_rl.synthetic.budget import RunBudget
from vehicle_task_rl.training.day_entrypoint import RunLock
from vehicle_task_rl.training.trainer import load_feature_schema

RUN = 'single_case_probe_20261006'
LIMIT = 3600
MAX_UPDATES = 1000
BANK_HASH = '122b86fd9dc0b2ace988384fcc603f097af97647482d4e06e91c5940c0951ac4'
INITIAL_HASH = '737e1b9104cd8f6094c10b828dd7c305089c2cb305b4d595236755febbd47904'
MIXED_BEST_HASH = '00813bdb0291231230fc40c31438d3cb7a643942fe88e3893a9ac3e770ccb755'


def load_bank(path, expected_hash):
    path = Path(path)
    if sha(path) != expected_hash:
        raise ValueError('Frozen tiny bank hash differs')
    rows = json.loads(path.read_text(encoding='utf-8'))
    bank = tuple(DailyInstance(
        row['instance_id'], DatasetSplit(row['split']),
        tuple(Vehicle(**v) for v in row['vehicles']), tuple(Task(**t) for t in row['tasks']),
        tuple(map(tuple, row['initial_empty_min'])), tuple(map(tuple, row['successor_empty_min'])),
        row['h_ref']) for row in rows)
    if sha(path) != expected_hash:
        raise ValueError('Frozen tiny bank hash changed while loading')
    if (len(bank) != 6 or [d.n_tasks for d in bank] != [4, 4, 6, 6, 8, 8] or
            len({d.instance_id for d in bank}) != 6 or
            any(d.split != DatasetSplit.TRAIN for d in bank)):
        raise ValueError('Unexpected frozen diagnostic bank')
    for day in bank:
        eligible(day)
    return bank


def collect_single_case(model, day, schema, should_stop=lambda: False):
    if day.n_tasks != 4:
        raise ValueError('Only the selected four-task case may enter training')
    buffer, rows = RolloutBuffer(), []
    model.eval()
    for _ in range(9):
        rows.append(rollout(model, day, schema, deterministic=False, buffer=buffer,
                            should_stop=should_stop))
    if len(buffer) != 36 or sum(entry.done for entry in buffer.entries) != 9:
        raise ValueError('Single-case buffer is not nine complete days')
    buffer.finish(gamma=1., gae_lambda=.95)
    return buffer, rows


def decision_trace(model, day, schema, should_stop=lambda: False):
    if not 1 <= day.n_tasks <= 4:
        raise ValueError('Exact decision tree is bounded to at most four tasks')
    eligible(day)
    template = build_state_graph_template(day, schema)
    env = new_env()
    env.reset(day)
    device = next(model.parameters()).device

    def visit(state):
        if should_stop():
            raise TimeoutError('Incomplete exact decision tree discarded')
        if not state.remaining_mask.any():
            return {'optimal': 0., 'policy': 0., 'terminal': True}
        graph = build_state_graph(day, state.observation(), schema, 5, template=template,
                                  action_time_features=True)
        if not np.array_equal(graph.action_pairs, state.feasible_actions()):
            raise ValueError('Trace action order differs from protected environment')
        with torch.no_grad():
            logits, value = model(graph.to(device))
            probabilities = torch.softmax(logits, dim=0).detach().cpu().double().numpy()
        if (not np.isfinite(probabilities).all() or not torch.isfinite(value).all() or
                not np.isclose(probabilities.sum(), 1., atol=1e-6)):
            raise ValueError('Nonfinite trace policy/value')
        children, immediate, costs = [], [], []
        for action_index in range(len(graph.action_pairs)):
            child_env = copy.deepcopy(state)
            _, reward, _, info = child_env.step(action_index)
            child = visit(child_env)
            children.append(child)
            immediate.append(float(info['tardiness_min']))
            if not math.isclose(immediate[-1], -reward * REWARD_SCALE, abs_tol=1e-7):
                raise ValueError('Trace reward differs from sole tardiness objective')
            costs.append(immediate[-1] + child['optimal'])
        return {'terminal': False, 'optimal': min(costs),
            'policy': float(sum(float(p) * (c + child['policy'])
                                for p, c, child in zip(probabilities, immediate, children))),
            'pairs': graph.action_pairs.tolist(), 'probabilities': probabilities.tolist(),
            'value': float(value), 'immediate': immediate, 'costs': costs,
            'selected': int(torch.argmax(logits)), 'children': children,
            'remaining_tasks': int(state.remaining_mask.sum())}

    root = visit(env)
    steps, node, incurred, regrets = [], root, 0., 0.
    while not node['terminal']:
        selected = node['selected']
        regret = node['costs'][selected] - node['optimal']
        predicted = -node['value'] * REWARD_SCALE
        actions = [{'action': pair, 'probability': p,
            'best_possible_remaining_tardiness': cost,
            'best_possible_final_tardiness': incurred + cost,
            'is_optimal_action': math.isclose(cost, node['optimal'], abs_tol=1e-7)}
            for pair, p, cost in zip(node['pairs'], node['probabilities'], node['costs'])]
        steps.append({'step': len(steps) + 1, 'remaining_tasks': node['remaining_tasks'],
            'selected_action': node['pairs'][selected], 'selected_probability': node['probabilities'][selected],
            'immediate_tardiness': node['immediate'][selected], 'regret_min': regret,
            'optimal_remaining_tardiness': node['optimal'],
            'exact_policy_remaining_tardiness': node['policy'],
            'critic_predicted_remaining_tardiness': predicted,
            'critic_error_min': predicted - node['policy'], 'actions': actions})
        incurred += node['immediate'][selected]
        regrets += regret
        node = node['children'][selected]
    if not math.isclose(regrets, incurred - root['optimal'], abs_tol=1e-7):
        raise ValueError('Action regret does not telescope to the final optimality gap')
    if should_stop():
        raise TimeoutError('Exact trace deadline before publication')
    return {'instance_id': day.instance_id, 'exact': True,
        'exact_total_tardiness': root['optimal'], 'greedy_total_tardiness': incurred,
        'exact_policy_expected_tardiness': root['policy'], 'regret_sum': regrets,
        'first_positive_regret_step': next((r['step'] for r in steps if r['regret_min'] > 1e-7), None),
        'value_target': 'current stochastic policy expectation, not optimal continuation', 'steps': steps}


def validate_start_state(state, normalization_hash):
    expected = {'run': 'tiny_overfit_probe_20261006', 'update': 0, 'seed': SEED,
        'case_hash': BANK_HASH, 'normalization_hash': normalization_hash, 'reward_scale': REWARD_SCALE}
    if (any(state.get(k) != v for k, v in expected.items()) or
            type(state.get('update')) is not int or not state.get('model_state') or
            any(not torch.isfinite(t).all() for t in state['model_state'].values())):
        raise ValueError('Unapproved or nonfinite starting checkpoint')


def periodic_evaluation(model, bank, schema, should_stop):
    try:
        return evaluate(model, bank, schema, should_stop=should_stop)
    except TimeoutError:
        return None  # Expected work cutoff, not an algorithm failure.


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    results, checkpoints, snapshots = [root / folder / RUN for folder in ('results', 'checkpoints', 'snapshots')]
    for folder in (results, checkpoints, snapshots):
        if folder.resolve() != folder.absolute() or not folder.resolve().is_relative_to(root):
            raise ValueError('Output alias or project escape')
    check_fresh(results, checkpoints, snapshots=snapshots)
    with RunLock(results):
        # Another process can finish between the first check and lock acquisition.
        check_fresh(results, checkpoints, snapshots=snapshots)
        budget = RunBudget(results / 'budget.json', LIMIT)
        budget.begin_session()
        startup_clock, reserve = time.monotonic(), 180.

        def stop_work():
            return budget.elapsed_seconds() >= LIMIT - reserve

        def stop_closure():
            return budget.elapsed_seconds() >= LIMIT - reserve / 2

        def log(event, **fields):
            row = {'event': event, 'time_utc': time.time(),
                   'elapsed_seconds': budget.elapsed_seconds(), **fields}
            with (results / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)

        def prior_paths():
            directories = [root / f / run for run in ('critic_warmup_probe_20261006',
                'tiny_overfit_probe_20261006') for f in ('results', 'checkpoints', 'diagnostics', 'snapshots')]
            return [p for d in directories for p in d.rglob('*') if p.is_file()] + [
                root / 'experiments/tiny_overfit_probe_20261006.py',
                root / 'tests/day/test_tiny_overfit_probe.py']

        own_files = [Path(__file__), root / 'tests/day/test_single_case_probe.py']
        own_before = file_hashes(own_files)
        protected_config = {**FORMAL_CONFIG, 'project_root': str(root)}
        summary = {'run': RUN, 'status': 'running', 'complete': False, 'BC_epochs': 0,
            'generalization_claim': False, 'convergence_claim': False,
            'limit_seconds': LIMIT, 'max_updates': MAX_UPDATES, 'seed': SEED,
            'initialization': 'exact frozen update-zero random model; fresh optimizer and budget',
            'training_case_id': 'diagnostic_tiny_0_4', 'episodes_per_update': 9,
            'rollout_transitions_per_update': 36, 'formal_data_modified': None,
            'safety_verified': False}
        before, prior_before, primary_error = None, None, None
        try:
            log('startup', pid=os.getpid(), protocol='single frozen case only; same 36-step buffer; oracle evaluation only')
            before = capture_identity(protected_config)
            prior_before = file_hashes(prior_paths())
            reserve = max(180., 2 * (time.monotonic() - startup_clock) + 120.)
            if stop_work():
                raise TimeoutError('Insufficient work budget after safety audit')
            snapshots.mkdir(parents=True, exist_ok=True)
            for path in own_files:
                shutil.copy2(path, snapshots / path.name)
            atomic_json(snapshots / 'source_before.json', own_before)
            atomic_json(snapshots / 'protected_before.json', before)
            atomic_json(snapshots / 'prior_before.json', prior_before)
            bank = load_bank(root / 'results/tiny_overfit_probe_20261006/tiny_days.json', BANK_HASH)
            day = bank[0]
            atomic_json(results / 'frozen_case.json', asdict(day))
            cfg = ExperimentConfig.load(root / 'configs/train_day_v2.yaml')
            schema, _, norm_hash = load_feature_schema(cfg.processed_dir / 'normalization.json')
            parent_path = root / 'checkpoints/tiny_overfit_probe_20261006/initial.pt'
            mixed_path = root / 'checkpoints/tiny_overfit_probe_20261006/best_training.pt'
            if sha(parent_path) != INITIAL_HASH or sha(mixed_path) != MIXED_BEST_HASH:
                raise ValueError('Approved tiny checkpoint pointer changed')
            parent, mixed = load_probe_checkpoint(parent_path), load_probe_checkpoint(mixed_path)
            validate_start_state(parent, norm_hash)
            if (sha(parent_path) != INITIAL_HASH or sha(mixed_path) != MIXED_BEST_HASH or
                    mixed['run'] != 'tiny_overfit_probe_20261006' or mixed['update'] != 775 or
                    mixed['case_hash'] != BANK_HASH or mixed['normalization_hash'] != norm_hash):
                raise ValueError('Checkpoint identity changed during handoff')
            configure_determinism()
            torch.set_num_threads(1)
            torch.manual_seed(SEED)
            # Construct exactly the old architecture to retain its post-init RNG state.
            graph = build_state_graph(day, new_env().reset(day), schema, 5, action_time_features=True)
            model = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], 128, 2, 3).to(args.device)
            model.load_state_dict(parent['model_state'], strict=True)
            initial_state = copy.deepcopy(model.state_dict())
            optimizer, ppo = make_ppo(model, schema, stop_work)
            mixed_model = copy.deepcopy(model)
            mixed_model.load_state_dict(mixed['model_state'], strict=True)
            reference = exact_reference(day, stop_work)
            if reference['total_tardiness'] != 31:
                raise ValueError('Approved case optimal cost changed')
            initial = evaluate(model, bank, schema, samples=20, should_stop=stop_work)
            mixed_eval = evaluate(mixed_model, bank, schema, samples=20, should_stop=stop_work)
            initial_trace = decision_trace(model, day, schema, stop_work)
            mixed_trace = decision_trace(mixed_model, day, schema, stop_work)
            if initial['days'][0]['total_tardiness'] != 212 or mixed_eval['days'][0]['total_tardiness'] != 52:
                raise ValueError('Frozen initial/mixed reference scores do not reproduce')
            atomic_json(results / 'initial_traces.json', {'initial': initial_trace, 'mixed_best': mixed_trace})
            log('starting_points_verified', initial_target=212, mixed_best_target=52,
                exact_target=31, initial_trace_gap=initial_trace['regret_sum'],
                mixed_trace_gap=mixed_trace['regret_sum'], safety_reserve_seconds=reserve,
                initial_pointer_sha256=INITIAL_HASH, frozen_bank_sha256=BANK_HASH)

            def save(name, update, *, evaluation_only=False):
                save_probe_checkpoint(checkpoints / name, {'run': RUN, 'update': update,
                    'model_state': model.state_dict(), 'optimizer_state': None if evaluation_only else optimizer.state_dict(),
                    'evaluation_only': evaluation_only, 'resume_authorized': False,
                    'elapsed_seconds': budget.elapsed_seconds(), 'limit_seconds': LIMIT,
                    'bank_hash': BANK_HASH, 'training_case_id': day.instance_id,
                    'initial_pointer_hash': INITIAL_HASH, 'normalization_hash': norm_hash,
                    'source_hashes': own_before, 'seed': SEED, 'reward_scale': REWARD_SCALE})

            save('initial.pt', 0, evaluation_only=True)
            best, best_state, best_update = initial, copy.deepcopy(model.state_dict()), 0
            updates, steps, optimized, covered, sampled_episodes = 0, 0, 0, 0, 0
            while updates < MAX_UPDATES and not stop_work():
                try:
                    buffer, rows = collect_single_case(model, day, schema, stop_work)
                except TimeoutError:
                    break  # Never optimize a partial day/buffer.
                model.train()
                stats = ppo.update(buffer)
                if (any(not math.isfinite(float(v)) for v in stats.values()) or
                        any(not torch.isfinite(t).all() for t in model.state_dict().values())):
                    raise ValueError('Nonfinite PPO update/model')
                sampled_episodes += len(rows)
                if stats['optimized_transitions'] <= 0:
                    break
                updates += 1
                steps += int(stats['ppo_minibatches'])
                optimized += int(stats['optimized_transitions'])
                covered += int(stats['unique_optimized_transitions'])
                log('ppo_update', update=updates, rollout_transitions=len(buffer),
                    sampled_episode_mean_tardiness=float(np.mean([r['total_tardiness'] for r in rows])), **stats)
                if updates % 25 == 0 and not stop_work():
                    evaluation = periodic_evaluation(model, bank, schema, stop_work)
                    if evaluation is None:
                        log('work_cutoff_during_evaluation', update=updates)
                        break
                    target = evaluation['days'][0]['total_tardiness']
                    if target < best['days'][0]['total_tardiness']:
                        best, best_state, best_update = evaluation, copy.deepcopy(model.state_dict()), updates
                    log('training_case_evaluation', update=updates, target_tardiness=target,
                        best_target_tardiness=best['days'][0]['total_tardiness'],
                        diagnostic_other_five_tardiness=sum(r['total_tardiness'] for r in evaluation['days'][1:]))
                    save('latest.pt', updates)
            final = evaluate(model, bank, schema, samples=20, should_stop=stop_closure)
            if final['days'][0]['total_tardiness'] < best['days'][0]['total_tardiness']:
                best, best_state, best_update = final, copy.deepcopy(model.state_dict()), updates
            final_trace = decision_trace(model, day, schema, stop_closure)
            save('latest.pt', updates)
            latest_state = copy.deepcopy(model.state_dict())
            model.load_state_dict(best_state)
            best = evaluate(model, bank, schema, samples=20, should_stop=stop_closure)
            best_trace = decision_trace(model, day, schema, stop_closure)
            save('best_training.pt', best_update, evaluation_only=True)
            committed = load_probe_checkpoint(checkpoints / 'best_training.pt')
            if any(not torch.equal(committed['model_state'][k].to(best_state[k].device), best_state[k]) for k in best_state):
                raise ValueError('Published best weights differ from evaluation')
            for evaluation, trace in ((initial, initial_trace), (mixed_eval, mixed_trace),
                                       (final, final_trace), (best, best_trace)):
                if (trace['exact_total_tardiness'] != 31 or
                        trace['greedy_total_tardiness'] != evaluation['days'][0]['total_tardiness']):
                    raise ValueError('Decision-tree replay differs from actual greedy rollout')
            atomic_json(results / 'decision_traces.json', {'initial': initial_trace, 'mixed_best': mixed_trace,
                'single_final': final_trace, 'single_best': best_trace})
            summary.update(status='update_limit' if updates == MAX_UPDATES else 'time_limit',
                ppo_updates=updates, optimizer_steps=steps, optimized_transitions=optimized,
                within_update_unique_optimized_positions=covered, sampled_complete_episodes=sampled_episodes,
                initial=initial, mixed_best=mixed_eval, final=final, best_training=best,
                best_training_update=best_update, exact_reference=reference,
                target_best_reached_optimal=math.isclose(best['days'][0]['total_tardiness'], 31., abs_tol=1e-7),
                latest_changed_tensors=sum(not torch.equal(initial_state[k], latest_state[k]) for k in initial_state),
                best_changed_tensors=sum(not torch.equal(initial_state[k], best_state[k]) for k in initial_state),
                model_tensors_finite=True)
            log('training_finished', updates=updates, initial_target=212,
                mixed_target=52, final_target=final['days'][0]['total_tardiness'],
                best_target=best['days'][0]['total_tardiness'], exact_target=31)
            summary['complete'] = True  # Still contingent on failure-safe audit and final clock.
        except BaseException as error:
            primary_error = error
            summary.update(status='failed', complete=False, error=f'{type(error).__name__}: {error}')
            raise
        finally:
            # Required even on training, evaluation, checkpoint, or startup failure.
            safety_error = None
            try:
                after = capture_identity(protected_config)
                prior_after, own_after = file_hashes(prior_paths()), file_hashes(own_files)
                atomic_json(snapshots / 'source_after.json', own_after)
                if before is None or prior_before is None:
                    raise ValueError('Safety baseline unavailable; preservation not verified')
                if before != after or prior_before != prior_after or own_before != own_after:
                    raise ValueError('Protected/prior/source files changed')
                atomic_json(results / 'safety_audit.json', {'unchanged': True,
                    'protected_manifest_files': 1321, 'formal_source_files': 154,
                    'parent_manifest_files': 21, 'frozen_data_files': 2223,
                    'old_formal_artifacts': len(before['old_artifacts']), 'prior_probe_files': len(prior_after),
                    'source_after_sha256': sha(snapshots / 'source_after.json'), 'frozen_data_hash': after['data_hash']})
                summary.update(safety_verified=True, formal_data_modified=False)
            except BaseException as error:
                safety_error = error
                summary.update(complete=False, safety_verified=False, formal_data_modified=None,
                    safety_error=f'{type(error).__name__}: {error}')
                if primary_error is None:
                    summary['status'] = 'safety_failed'
                atomic_json(results / 'safety_audit.json', {'unchanged': False, 'verified': False,
                    'error': summary['safety_error'], 'meaning': 'preservation gate failed, not a verified unchanged claim'})
            summary['elapsed_seconds'] = budget.elapsed_seconds()
            atomic_json(results / 'summary.json', summary)
            log('closure_checks', status=summary['status'], complete=summary['complete'],
                safety_verified=summary['safety_verified'])
            budget.close_session()
            summary['elapsed_seconds'] = budget.elapsed_seconds()
            if budget.expired():
                summary.update(status='closure_budget_exceeded', complete=False)
            atomic_json(results / 'summary.json', summary)
            if safety_error is not None and primary_error is None:
                raise safety_error
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
