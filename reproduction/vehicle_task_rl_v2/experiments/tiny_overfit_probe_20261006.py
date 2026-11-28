"""One authorized, fresh-only, one-hour tiny-day PPO diagnostic.

Handcrafted cases are NOT formal data or a generalization benchmark. Exact
answers and heuristics are evaluation only: neither enters PPO gradients.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import copy
from dataclasses import asdict
from functools import lru_cache
import itertools
import json
import math
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch

from experiments.critic_warmup_probe import FORMAL_CONFIG as PROTECTED_CONFIG
from experiments.critic_probe.runner import (atomic_json, capture_identity, check_fresh,
    load_probe_checkpoint, save_probe_checkpoint)
from experiments.critic_probe.trajectory import configure_determinism, sha, REWARD_SCALE
from vehicle_task_rl.algorithms.ppo import PPO, RolloutBuffer
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task
from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from vehicle_task_rl.synthetic.budget import RunBudget
from vehicle_task_rl.synthetic.day_audit import load_day_instances
from vehicle_task_rl.training.day_entrypoint import RunLock
from vehicle_task_rl.training.teachers import dispatch_schedule, replay_schedule
from vehicle_task_rl.training.trainer import load_feature_schema

RUN = 'tiny_overfit_probe_20261006'
SEED = 20261006
LIMIT = 3600
MAX_UPDATES = 1000


def eligible(day):
    indices = [i for i, v in enumerate(day.vehicles) if v.category == '货车' and v.tonnage >= 8]
    if len(indices) != 2:
        raise ValueError('Diagnostic requires exactly two eligible 8-ton trucks')
    if any(t.required_category != '货车' or t.minimum_tonnage != 8 for t in day.tasks):
        raise ValueError('Unexpected diagnostic compatibility')
    return indices


def build_bank(vehicles):
    """Six fixed conflict cases; keep the original fleet, do not slice formal tasks."""
    bank = []
    for index, size in enumerate((4, 4, 6, 6, 8, 8)):
        rng = np.random.default_rng(SEED + index)
        processing = np.array([45, 30, 48, 25, 38, 42, 28, 46])[:size]
        processing = processing + rng.integers(-2, 3, size)
        dues = np.array([20, 35, 110, 60, 70, 125, 55, 145])[:size]
        dues = dues + rng.integers(-3, 4, size)
        order = rng.permutation(size)
        tasks = []
        for j, original in enumerate(order):
            lon, lat = 121.6305 + .003 * j, 31.3431 + .002 * ((j + index) % 3)
            tasks.append(Task(f'tiny_{index}_{j}', f'diagnostic_{index}_{j}', '卡车运输',
                '货车', 8, lon, lat, lon + .001, lat + .001,
                float(processing[original]) / 2 - 3, 6,
                float(processing[original]) / 2 - 3, float(dues[original])))
        initial = tuple(tuple(float(x) for x in row) for row in rng.integers(1, 9, (len(vehicles), size)))
        successor = rng.integers(1, 9, (size, size)).astype(float)
        np.fill_diagonal(successor, 0)
        day = DailyInstance(f'diagnostic_tiny_{index}_{size}', DatasetSplit.TRAIN,
            tuple(vehicles), tuple(tasks), initial, tuple(map(tuple, successor)), 540.)
        eligible(day)
        bank.append(day)
    return tuple(bank)


def exact_reference(day, should_stop):
    """Enumerate all pairs of ordered routes, covering every possible schedule.

    Task processing is vehicle independent. A permutation plus a split gives
    two ordered routes; interleaving actions across routes cannot change cost.
    A conservative bound proves every compatible route finishes before 720.
    """
    vehicles = eligible(day)
    max_empty = max(max(map(max, day.initial_empty_min)), max(map(max, day.successor_empty_min)))
    if day.n_tasks * (max(t.processing_min for t in day.tasks) + max_empty) > 720:
        raise ValueError('Cannot prove all route schedules meet horizon')
    if should_stop():
        raise TimeoutError('Reference deadline')

    @lru_cache(None)
    def route(vehicle, tasks):
        if not tasks:
            return 0., 0.
        cost, finish = route(vehicle, tasks[:-1])
        task = tasks[-1]
        empty = day.initial_empty_min[vehicle][task] if len(tasks) == 1 else day.successor_empty_min[tasks[-2]][task]
        finish += empty + day.tasks[task].processing_min
        return cost + max(0., finish - day.tasks[task].due_min), finish

    best, pair, candidates = math.inf, None, 0
    for permutation in itertools.permutations(range(day.n_tasks)):
        for split in range(day.n_tasks + 1):
            candidates += 1
            if candidates % 4096 == 0 and should_stop():
                raise TimeoutError('Reference incomplete: never label exact')
            a, b = permutation[:split], permutation[split:]
            cost = route(vehicles[0], a)[0] + route(vehicles[1], b)[0]
            if cost < best:
                best, pair = cost, (a, b)
    if should_stop():
        raise TimeoutError('Reference incomplete: never label exact')
    actions = [(v, task) for v, sequence in zip(vehicles, pair) for task in sequence]
    replay = replay_schedule(day, actions, env_factory=new_env)
    if not math.isclose(replay.total_tardiness, best, abs_tol=1e-8):
        raise ValueError('Oracle and protected environment disagree')
    return {'instance_id': day.instance_id, 'exact': True, 'total_tardiness': best,
            'action_pairs': actions, 'enumerated_schedules': candidates,
            'all_schedule_horizon_bound': day.n_tasks * (max(t.processing_min for t in day.tasks) + max_empty)}


def new_env():
    return VehicleTaskEnv(balance_lambda=0, reward_scale_min=REWARD_SCALE, day_horizon_min=720)


def rollout(model, day, schema, *, deterministic, buffer=None, should_stop=lambda: False):
    env = new_env()
    obs = env.reset(day)
    template = build_state_graph_template(day, schema)
    reward_sum, actions = 0., []
    for _ in day.tasks:
        if should_stop():
            raise TimeoutError('Partial rollout discarded')
        graph = build_state_graph(day, obs, schema, 5, template=template, action_time_features=True)
        with torch.no_grad():
            output = model.act(graph.to(next(model.parameters()).device), deterministic=deterministic)
        if not torch.isfinite(output.value) or not torch.isfinite(output.log_prob):
            raise ValueError('Nonfinite policy')
        if not np.array_equal(graph.action_pairs, env.feasible_actions()):
            raise ValueError('Graph action order mismatch')
        next_obs, reward, done, _ = env.step(output.action_index)
        if buffer is not None:
            buffer.add(day, obs, output.action_pair, float(output.log_prob), float(output.value),
                       reward, done, graph=graph)
        actions.append(output.action_pair)
        obs, reward_sum = next_obs, reward_sum + reward
    metrics = compute_metrics(env)
    if (not done or metrics.makespan > 720 or
            not math.isclose(-reward_sum * REWARD_SCALE, metrics.total_tardiness, abs_tol=1e-7)):
        raise ValueError('Completion and sole tardiness reward disagree')
    return {'instance_id': day.instance_id, **asdict(metrics), 'actions': actions,
            'guard_seconds': env.guard_seconds, 'complete': True}


def evaluate(model, bank, schema, *, samples=0, should_stop=lambda: False):
    devices = [next(model.parameters()).device.index or 0] if next(model.parameters()).is_cuda else []
    # Evaluation does not alter the sampling stream used for training.
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(SEED + 100000)
        model.eval()
        rows = [rollout(model, d, schema, deterministic=True, should_stop=should_stop) for d in bank]
        if samples:
            for day, row in zip(bank, rows):
                values = [rollout(model, day, schema, deterministic=False,
                                  should_stop=should_stop)['total_tardiness'] for _ in range(samples)]
                row.update(stochastic_mean=float(np.mean(values)), stochastic_std=float(np.std(values)),
                           stochastic_samples=samples)
    return {'days': rows, 'total_tardiness': sum(r['total_tardiness'] for r in rows),
            'stochastic_total_mean': sum(r['stochastic_mean'] for r in rows) if samples else None}


def make_ppo(model, schema, should_stop=lambda: False):
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
    ppo = PPO(model, optimizer, schema, top_k=5, clip_ratio=.2, entropy_coefficient=.01,
        value_coefficient=.5, max_grad_norm=.5, epochs=4, minibatch_size=32,
        action_time_features=True, target_kl=.02, full_buffer_diagnostics=True, should_stop=should_stop)
    return optimizer, ppo


def file_hashes(paths):
    return {str(p.resolve()): sha(p) for p in paths if p.is_file()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    results, checkpoints, snapshots = [root / folder / RUN for folder in ('results', 'checkpoints', 'snapshots')]
    for folder in (results, checkpoints, snapshots):
        if folder.resolve() != folder.absolute() or not folder.resolve().is_relative_to(root):
            raise ValueError('Output path alias/escape')
    check_fresh(results, checkpoints, snapshots=snapshots)
    with RunLock(results):
        budget = RunBudget(results / 'budget.json', LIMIT)
        budget.begin_session()
        started = time.monotonic()
        reserve = 180.
        def stop_work():
            return budget.elapsed_seconds() >= LIMIT - reserve
        def log(event, **fields):
            row = {'event': event, 'elapsed_seconds': budget.elapsed_seconds(), **fields}
            with (results / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
        own_files = [Path(__file__), root / 'tests/day/test_tiny_overfit_probe.py']
        own_before = file_hashes(own_files)
        protected_cfg = {**PROTECTED_CONFIG, 'project_root': str(root)}
        prior_dirs = [root / f / 'critic_warmup_probe_20261006' for f in ('results', 'checkpoints', 'diagnostics', 'snapshots')]
        prior_paths = [p for directory in prior_dirs for p in directory.rglob('*') if p.is_file()]
        summary = {'run': RUN, 'status': 'running', 'generalization_claim': False,
                   'convergence_claim': False, 'BC_epochs': 0, 'from_scratch': True,
                   'limit_seconds': LIMIT, 'max_updates': MAX_UPDATES}
        try:
            log('startup', pid=os.getpid(), protocol='fixed six handcrafted days; PPO only; oracle evaluation only')
            before = capture_identity(protected_cfg)
            prior_before = file_hashes(prior_paths)
            reserve = max(180., 2 * (time.monotonic() - started) + 60)
            snapshots.mkdir(parents=True, exist_ok=True)
            for path in own_files:
                shutil.copy2(path, snapshots / path.name)
            atomic_json(snapshots / 'source_before.json', own_before)
            atomic_json(snapshots / 'protected_before.json', before)
            atomic_json(snapshots / 'prior_probe_before.json', prior_before)
            configure_determinism()
            torch.set_num_threads(1)
            random.seed(SEED)
            np.random.seed(SEED)
            torch.manual_seed(SEED)
            cfg = ExperimentConfig.load(root / 'configs/train_day_v2.yaml')
            bank = build_bank(load_day_instances(cfg.processed_dir, 'train')[0].vehicles)
            atomic_json(results / 'tiny_days.json', [asdict(d) for d in bank])
            log('cases_frozen', tasks=[d.n_tasks for d in bank], fleet_size=len(bank[0].vehicles),
                cases_sha256=sha(results / 'tiny_days.json'), safety_reserve_seconds=reserve)
            reference_deadline = min(budget.elapsed_seconds() + 300, LIMIT - reserve)
            references = [exact_reference(d, lambda: budget.elapsed_seconds() >= reference_deadline) for d in bank]
            baselines = {d.instance_id: {rule: dispatch_schedule(d, rule, env_factory=new_env).total_tardiness
                         for rule in ('ect', 'edd', 'min_slack')} for d in bank}
            atomic_json(results / 'references.json', {'exact': references, 'heuristics': baselines})
            schema, _, norm_hash = load_feature_schema(cfg.processed_dir / 'normalization.json')
            graph = build_state_graph(bank[0], new_env().reset(bank[0]), schema, 5, action_time_features=True)
            model = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1],
                hidden_size=128, message_passing_layers=2, candidate_feature_size=3).to(args.device)
            initial_state = copy.deepcopy(model.state_dict())
            optimizer, ppo = make_ppo(model, schema, stop_work)
            initial = evaluate(model, bank, schema, samples=20, should_stop=stop_work)
            oracle_total = sum(r['total_tardiness'] for r in references)
            best, best_state, best_update = initial, copy.deepcopy(model.state_dict()), 0
            log('initial_evaluation', total_tardiness=initial['total_tardiness'],
                stochastic_total_mean=initial['stochastic_total_mean'], exact_total=oracle_total)
            def save(name, update, *, evaluation_only=False):
                save_probe_checkpoint(checkpoints / name, {'model_state': model.state_dict(),
                    'optimizer_state': None if evaluation_only else optimizer.state_dict(), 'update': update,
                    'evaluation_only': evaluation_only, 'resume_authorized': False,
                    'elapsed_seconds': budget.elapsed_seconds(), 'run': RUN,
                    'case_hash': sha(results / 'tiny_days.json'), 'normalization_hash': norm_hash,
                    'source_hashes': own_before, 'seed': SEED, 'reward_scale': REWARD_SCALE})
            save('initial.pt', 0)
            updates, optimizer_steps, optimized_transitions = 0, 0, 0
            last = initial
            order_rng = random.Random(SEED)
            while updates < MAX_UPDATES and not stop_work():
                order = list(bank)
                order_rng.shuffle(order)
                buffer = RolloutBuffer()
                model.eval()
                try:
                    for day in order:
                        rollout(model, day, schema, deterministic=False, buffer=buffer, should_stop=stop_work)
                except TimeoutError:
                    break
                buffer.finish(gamma=1., gae_lambda=.95)
                model.train()
                stats = ppo.update(buffer)
                if any(not math.isfinite(float(v)) for v in stats.values()):
                    raise ValueError('Nonfinite PPO diagnostics')
                if any(not torch.isfinite(t).all() for t in model.state_dict().values()):
                    raise ValueError('Nonfinite model')
                if stats['optimized_transitions'] <= 0:
                    break
                updates += 1
                optimizer_steps += int(stats['ppo_minibatches'])
                optimized_transitions += int(stats['optimized_transitions'])
                log('ppo_update', update=updates, rollout_transitions=len(buffer), **stats)
                if updates % 25 == 0 and not stop_work():
                    last = evaluate(model, bank, schema, should_stop=stop_work)
                    if last['total_tardiness'] < best['total_tardiness']:
                        best, best_state, best_update = last, copy.deepcopy(model.state_dict()), updates
                    log('training_case_evaluation', update=updates, total_tardiness=last['total_tardiness'],
                        best_total_tardiness=best['total_tardiness'], exact_total=oracle_total)
                    save('latest.pt', updates)
            # Reserved closure time covers actual end evaluation, checkpoint replay, and all hashes.
            final = evaluate(model, bank, schema, samples=20,
                should_stop=lambda: budget.elapsed_seconds() >= LIMIT - reserve / 2)
            if final['total_tardiness'] < best['total_tardiness']:
                best, best_state, best_update = final, copy.deepcopy(model.state_dict()), updates
            save('latest.pt', updates)
            latest_state = copy.deepcopy(model.state_dict())
            model.load_state_dict(best_state)
            best = evaluate(model, bank, schema, samples=20,
                should_stop=lambda: budget.elapsed_seconds() >= LIMIT - reserve / 2)
            save('best_training.pt', best_update, evaluation_only=True)
            committed = load_probe_checkpoint(checkpoints / 'best_training.pt')
            if any(not torch.equal(committed['model_state'][k].to(best_state[k].device), best_state[k]) for k in best_state):
                raise ValueError('Committed best differs from evaluated model')
            gap = initial['total_tardiness'] - oracle_total
            summary.update(status='update_limit' if updates == MAX_UPDATES else 'time_limit',
                ppo_updates=updates, optimizer_steps=optimizer_steps, optimized_transitions=optimized_transitions,
                initial=initial, final=final, best_training=best, best_training_update=best_update,
                exact_total=oracle_total, references=references, heuristics=baselines,
                training_greedy_gap_closed_fraction=(initial['total_tardiness']-best['total_tardiness']) / gap if gap > 0 else None,
                latest_changed_tensors=sum(not torch.equal(initial_state[k], latest_state[k]) for k in initial_state),
                best_changed_tensors=sum(not torch.equal(initial_state[k], best_state[k]) for k in initial_state),
                model_tensors_finite=True, best_pointer_sha256=sha(checkpoints / 'best_training.pt'))
            log('training_finished', updates=updates, initial=initial['total_tardiness'],
                final=final['total_tardiness'], best=best['total_tardiness'], exact=oracle_total)
            after = capture_identity(protected_cfg)
            prior_after = file_hashes(prior_paths)
            own_after = file_hashes(own_files)
            if before != after or prior_before != prior_after or own_before != own_after:
                raise ValueError('Protected input/source/prior result changed')
            atomic_json(snapshots / 'source_after.json', own_after)
            atomic_json(results / 'safety_audit.json', {'unchanged': True,
                'protected_files': 1321, 'formal_source_files': 154, 'frozen_data_files': 2223,
                'old_formal_artifacts': len(before['old_artifacts']), 'prior_probe_files': len(prior_after),
                'source_after_sha256': sha(snapshots / 'source_after.json'),
                'frozen_data_hash': after['data_hash']})
            if budget.expired():
                summary['status'] = 'closure_budget_exceeded'
                summary['complete'] = False
            else:
                summary['complete'] = True
        except BaseException as error:
            summary.update(status='failed', complete=False, error=f'{type(error).__name__}: {error}')
            atomic_json(results / 'summary.json', summary)
            raise
        finally:
            budget.close_session()
            summary['elapsed_seconds'] = budget.elapsed_seconds()
            atomic_json(results / 'summary.json', summary)
        log('safe_closure', status=summary['status'], complete=summary['complete'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
