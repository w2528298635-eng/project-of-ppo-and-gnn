"""Fresh paired PPO diagnostic: a zero-initialized remaining-count Critic input.

No formal data/source is modified. References and exact trees are evaluation
only. Both arms commit or roll back together under one bounded run clock.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from torch import nn

from experiments.critic_probe.runner import (atomic_json, capture_identity, check_fresh,
    load_probe_checkpoint, save_probe_checkpoint)
from experiments.critic_probe.trajectory import configure_determinism, sha, REWARD_SCALE
from experiments.critic_warmup_probe import FORMAL_CONFIG
from experiments.single_case_probe_20261006 import load_bank, validate_start_state, decision_trace
from experiments.tiny_overfit_probe_20261006 import (SEED, new_env, rollout, evaluate,
    make_ppo, file_hashes)
from vehicle_task_rl.algorithms.ppo import RolloutBuffer
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task
from vehicle_task_rl.graph.state_graph import build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic, _mean_by_batch
from vehicle_task_rl.synthetic.budget import RunBudget
from vehicle_task_rl.training.day_entrypoint import RunLock
from vehicle_task_rl.training.teachers import replay_schedule
from vehicle_task_rl.training.trainer import load_feature_schema

RUN = 'count_aware_probe_20261007'
LIMIT = 3600
MAX_PAIRS = 300
BANK_HASH = '122b86fd9dc0b2ace988384fcc603f097af97647482d4e06e91c5940c0951ac4'
INITIAL_HASH = '737e1b9104cd8f6094c10b828dd7c305089c2cb305b4d595236755febbd47904'
REFERENCES_HASH = '0f6c70c369cd8fe0178d0cc97d9ebd47de0ac828d4bb3b50fd482a96e78fa8b2'


class CountCriticHead(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = copy.deepcopy(base)
        # Construction must not perturb the common initial sampling stream.
        with torch.random.fork_rng(devices=[]):
            self.count_projection = nn.Linear(1, base[0].out_features, bias=False)
        self.count_projection.to(device=base[0].weight.device, dtype=base[0].weight.dtype)
        nn.init.zeros_(self.count_projection.weight)

    def forward(self, pooled, count):
        # Split projection preserves the original GEMM at the zero-input start.
        hidden = self.base[0](pooled) + self.count_projection(count)
        return self.base[2](self.base[1](hidden))


class CountAwareActorCritic(HeteroActorCritic):
    def __init__(self, parent, *, enabled, count_scale=8.):
        if not math.isfinite(count_scale) or count_scale <= 0:
            raise ValueError('Count scale must be positive and finite')
        nn.Module.__init__(self)
        self.enabled, self.count_scale = bool(enabled), float(count_scale)
        self.candidate_feature_size = parent.candidate_feature_size
        for name in ('vehicle_encoder', 'task_encoder', 'layers', 'edge_encoder', 'actor'):
            setattr(self, name, copy.deepcopy(getattr(parent, name)))
        self.critic = CountCriticHead(parent.critic)

    def forward(self, graph):
        if graph.candidate_index.shape[1] == 0:
            raise ValueError('actor requires at least one feasible action')
        vehicle_h, task_h = self.encode(graph)
        global_vehicle = _mean_by_batch(vehicle_h, graph.vehicle_batch, graph.num_graphs)
        global_task = _mean_by_batch(task_h, graph.task_batch, graph.num_graphs)
        vehicle_index, task_index = graph.candidate_index
        edge_h = self.edge_encoder(graph.candidate_attr)
        action_graph = graph.action_batch
        actor_input = torch.cat((vehicle_h[vehicle_index], task_h[task_index], edge_h,
            global_vehicle[action_graph], global_task[action_graph]), dim=-1)
        logits = self.actor(actor_input).squeeze(-1)
        count = torch.bincount(graph.task_batch, minlength=graph.num_graphs).to(
            dtype=task_h.dtype).reshape(-1, 1) / self.count_scale
        if not self.enabled:
            count = torch.zeros_like(count)
        value = self.critic(torch.cat((global_vehicle, global_task), dim=-1), count).squeeze(-1)
        if graph.num_graphs == 1:
            value = value.squeeze(0)
        return logits, value


def collect_mixed(model, bank, schema, update, should_stop=lambda: False):
    if (len(bank) != 6 or sorted(d.n_tasks for d in bank) != [4, 4, 6, 6, 8, 8]
            or len({d.instance_id for d in bank}) != 6
            or any(d.split != DatasetSplit.TRAIN for d in bank)):
        raise ValueError('Only six frozen complete training cases are allowed')
    order = list(bank)
    random.Random(SEED + update).shuffle(order)
    buffer = RolloutBuffer()
    model.eval()
    rows = [rollout(model, day, schema, deterministic=False, buffer=buffer,
        should_stop=should_stop) for day in order]
    if len(buffer) != 36 or sum(e.done for e in buffer.entries) != 6:
        raise ValueError('Mixed buffer must contain six complete days /36 transitions')
    buffer.finish(gamma=1., gae_lambda=.95)
    return buffer, rows


def make_arms(parent, schema, should_stop=lambda: False):
    arms = {}
    for name, enabled in (('control', False), ('count', True)):
        model = CountAwareActorCritic(parent, enabled=enabled)
        optimizer, ppo = make_ppo(model, schema, should_stop)
        arms[name] = dict(model=model, optimizer=optimizer, ppo=ppo)
    return arms


def run_pair(arms, bank, schema, update, should_stop=lambda: False):
    saved = {name: (copy.deepcopy(a['model'].state_dict()),
        copy.deepcopy(a['optimizer'].state_dict()), a['model'].training) for name, a in arms.items()}
    # manual_seed touches CUDA generators even for CPU models on a GPU host.
    devices = list(range(torch.cuda.device_count()))
    try:
        with torch.random.fork_rng(devices=devices):
            result = {}
            for name in ('control', 'count'):
                if should_stop():
                    raise TimeoutError('Pair deadline')
                torch.manual_seed(SEED + update)
                arm = arms[name]
                buffer, rows = collect_mixed(arm['model'], bank, schema, update, should_stop)
                arm['model'].train()
                stats = arm['ppo'].update(buffer)
                if should_stop():
                    raise TimeoutError('Optimization deadline; discard both arms')
                if (stats['optimized_transitions'] <= 0 or stats['optimization_coverage'] != 1
                        or stats['full_buffer_diagnostics_complete'] != 1
                        or any(not math.isfinite(float(v)) for v in stats.values())
                        or any(not torch.isfinite(t).all() for t in arm['model'].state_dict().values())):
                    raise ValueError('Incomplete/nonfinite paired optimization')
                actions = json.dumps([r['actions'] for r in rows], separators=(',', ':'))
                result[name] = {**stats, 'rollout_transitions': len(buffer),
                    'sampled_complete_days': len(rows), 'order_ids': [r['instance_id'] for r in rows],
                    'action_hash': hashlib.sha256(actions.encode()).hexdigest(),
                    'sampled_mean_tardiness': float(np.mean([r['total_tardiness'] for r in rows]))}
            if should_stop():
                raise TimeoutError('Pair publication deadline')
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


def alias_evaluation(model, vehicles, schema, should_stop=lambda: False):
    traces = []
    for n in (2, 4):
        tasks = tuple(Task(str(i), str(i), '卡车运输', '货车', 8, 121.6, 31.3,
            121.6, 31.3, 5, 0, 5, 5) for i in range(n))
        day = DailyInstance(f'alias_{n}', DatasetSplit.TRAIN, tuple(vehicles), tasks,
            tuple(tuple(0. for _ in tasks) for _ in vehicles),
            tuple(tuple(0. for _ in tasks) for _ in tasks), 540.)
        traces.append(decision_trace(model, day, schema, should_stop))
    return {'traces': traces, 'root_value_mse_min2': float(np.mean([
        t['steps'][0]['critic_error_min'] ** 2 for t in traces])),
        'predicted_count_delta_min': traces[1]['steps'][0]['critic_predicted_remaining_tardiness']
            - traces[0]['steps'][0]['critic_predicted_remaining_tardiness'],
        'policy_count_delta_min': traces[1]['exact_policy_expected_tardiness']
            - traces[0]['exact_policy_expected_tardiness']}


def comparison_gate(control, count, *, paired_updates, safety):
    if not safety:
        return 'safety_failed'
    if paired_updates != MAX_PAIRS:
        return 'partial'
    if (count['alias_final']['root_value_mse_min2'] < control['alias_final']['root_value_mse_min2']
            and count['final']['total_tardiness'] <= control['final']['total_tardiness']
            and count['best_training']['total_tardiness'] <= control['best_training']['total_tardiness']):
        return 'single_seed_candidate'
    return 'not_supported'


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
    with RunLock(results):
        check_fresh(results, checkpoints, snapshots=snapshots)
        budget = RunBudget(results / 'budget.json', LIMIT)
        budget.begin_session()
        started, reserve = time.monotonic(), 600.
        stop_work = lambda: budget.elapsed_seconds() >= LIMIT - reserve
        stop_closure = lambda: budget.elapsed_seconds() >= LIMIT - reserve / 2
        own = [Path(__file__), root / 'tests/day/test_count_aware_probe.py']
        own_before = None
        protected_cfg = {**FORMAL_CONFIG, 'project_root': str(root)}

        def prior_paths():
            runs = ('critic_warmup_probe_20261006', 'tiny_overfit_probe_20261006', 'single_case_probe_20261006')
            files = [p for r in runs for f in ('results', 'checkpoints', 'diagnostics', 'snapshots')
                for p in (root / f / r).rglob('*') if p.is_file()]
            return files + [root / 'experiments/tiny_overfit_probe_20261006.py',
                root / 'experiments/single_case_probe_20261006.py',
                root / 'tests/day/test_tiny_overfit_probe.py', root / 'tests/day/test_single_case_probe.py']

        def log(event, **fields):
            row = dict(event=event, time_utc=time.time(), elapsed_seconds=budget.elapsed_seconds(), **fields)
            with (results / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)

        before = prior_before = primary_error = None
        summary = dict(run=RUN, status='running', complete=False, safety_verified=False,
            formal_data_modified=None, convergence_claim=False, generalization_claim=False,
            BC_epochs=0, limit_seconds=LIMIT, max_paired_updates=MAX_PAIRS, seed=SEED,
            count_scale=8., actor_count_input=False, shared_encoder_trained=True,
            resume_authorized=False, paired_updates_completed=0)
        try:
            own_before = file_hashes(own)
            log('startup', pid=os.getpid(), protocol='paired whole-day PPO; references evaluation only')
            before = capture_identity(protected_cfg)
            prior_before = file_hashes(prior_paths())
            reserve = max(600., 2 * (time.monotonic() - started) + 300.)
            snapshots.mkdir(parents=True, exist_ok=True)
            for path in own:
                shutil.copy2(path, snapshots / path.name)
            atomic_json(snapshots / 'source_before.json', own_before)
            atomic_json(snapshots / 'protected_before.json', before)
            atomic_json(snapshots / 'prior_before.json', prior_before)
            bank = load_bank(root / 'results/tiny_overfit_probe_20261006/tiny_days.json', BANK_HASH)
            if stop_work():
                raise TimeoutError('Insufficient work budget after protection audit')
            cfg = ExperimentConfig.load(root / 'configs/train_day_v2.yaml')
            schema, _, norm_hash = load_feature_schema(cfg.processed_dir / 'normalization.json')
            initial_path = root / 'checkpoints/tiny_overfit_probe_20261006/initial.pt'
            if sha(initial_path) != INITIAL_HASH:
                raise ValueError('Initial pointer changed')
            parent_state = load_probe_checkpoint(initial_path)
            validate_start_state(parent_state, norm_hash)
            if sha(initial_path) != INITIAL_HASH:
                raise ValueError('Initial pointer changed during load')
            configure_determinism()
            torch.set_num_threads(1)
            torch.manual_seed(SEED)
            graph = build_state_graph(bank[0], new_env().reset(bank[0]), schema, 5, action_time_features=True)
            parent = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], 128, 2, 3).to(args.device)
            parent.load_state_dict(parent_state['model_state'], strict=True)
            arms = make_arms(parent, schema, stop_work)
            for day in bank:
                g = build_state_graph(day, new_env().reset(day), schema, 5, action_time_features=True).to(args.device)
                with torch.no_grad():
                    expected = parent(g)
                    for arm in arms.values():
                        actual = arm['model'](g)
                        if not all(torch.equal(a, b) for a, b in zip(actual, expected)):
                            raise ValueError('Zero-count initial policy/value not identical')
            ref_path = root / 'results/tiny_overfit_probe_20261006/references.json'
            if sha(ref_path) != REFERENCES_HASH:
                raise ValueError('Frozen reference changed')
            references = json.loads(ref_path.read_text(encoding='utf-8'))['exact']
            for day, ref, cost in zip(bank, references, (31, 34, 72, 79, 167, 159)):
                actual = replay_schedule(day, ref['action_pairs'], env_factory=new_env)
                if ref['instance_id'] != day.instance_id or ref['total_tardiness'] != cost or actual.total_tardiness != cost:
                    raise ValueError('Reference replay differs')
            if len(references) != 6 or sha(ref_path) != REFERENCES_HASH:
                raise ValueError('Reference identity/count differs')

            def save(name, file, update, evaluation_only=False):
                arm = arms[name]
                save_probe_checkpoint(checkpoints / name / file, dict(run=RUN, arm=name,
                    enabled=arm['model'].enabled, count_scale=8., architecture='count_aware_critic_v1',
                    update=update, model_state=arm['model'].state_dict(),
                    optimizer_state=None if evaluation_only else arm['optimizer'].state_dict(),
                    evaluation_only=evaluation_only, resume_authorized=False, seed=SEED,
                    source_hashes=own_before, bank_hash=BANK_HASH, initial_pointer_hash=INITIAL_HASH,
                    normalization_hash=norm_hash, reward_scale=REWARD_SCALE,
                    limit_seconds=LIMIT, elapsed_seconds=budget.elapsed_seconds()))

            reports, best_states, best_updates, totals = {}, {}, {}, {}
            for name, arm in arms.items():
                initial = evaluate(arm['model'], bank, schema, samples=20, should_stop=stop_work)
                if initial['total_tardiness'] != 2617:
                    raise ValueError('Frozen initial score does not reproduce')
                reports[name] = dict(initial=initial, best_training=initial)
                best_states[name], best_updates[name] = copy.deepcopy(arm['model'].state_dict()), 0
                totals[name] = dict(optimizer_steps=0, optimized_transitions=0, unique_positions=0, sampled_complete_days=0)
                save(name, 'initial.pt', 0, True)
            log('starting_points_verified', initial_tardiness=2617, exact_total=542, reserve_seconds=reserve)
            updates = 0
            while updates < MAX_PAIRS and not stop_work():
                pair = run_pair(arms, bank, schema, updates + 1, stop_work)
                if pair is None:
                    log('pair_rolled_back_at_deadline', next_update=updates + 1)
                    break
                updates += 1
                summary['paired_updates_completed'] = updates
                for name, stats in pair.items():
                    totals[name]['optimizer_steps'] += int(stats['ppo_minibatches'])
                    totals[name]['optimized_transitions'] += int(stats['optimized_transitions'])
                    totals[name]['unique_positions'] += int(stats['unique_optimized_transitions'])
                    totals[name]['sampled_complete_days'] += 6
                log('paired_ppo_update', update=updates, arms=pair)
                if updates % 25 == 0:
                    try:
                        evaluations = {n: evaluate(a['model'], bank, schema, should_stop=stop_work) for n, a in arms.items()}
                    except TimeoutError:
                        log('paired_evaluation_discarded_at_deadline', update=updates)
                        break
                    for name, evaluation in evaluations.items():
                        if evaluation['total_tardiness'] < reports[name]['best_training']['total_tardiness']:
                            reports[name]['best_training'] = evaluation
                            best_states[name], best_updates[name] = copy.deepcopy(arms[name]['model'].state_dict()), updates
                        save(name, 'latest.pt', updates)
                    log('paired_greedy_evaluation', update=updates,
                        totals={n: e['total_tardiness'] for n, e in evaluations.items()}, best_updates=best_updates)
            for name, arm in arms.items():
                model = arm['model']
                final = evaluate(model, bank, schema, samples=20, should_stop=stop_closure)
                if final['total_tardiness'] < reports[name]['best_training']['total_tardiness']:
                    best_states[name], best_updates[name] = copy.deepcopy(model.state_dict()), updates
                reports[name]['final'] = final
                reports[name]['alias_final'] = alias_evaluation(model, bank[0].vehicles, schema, stop_closure)
                reports[name]['final_four_task_traces'] = [decision_trace(model, day, schema, stop_closure) for day in bank[:2]]
                save(name, 'latest.pt', updates)
                model.load_state_dict(best_states[name], strict=True)
                reports[name]['best_training'] = evaluate(model, bank, schema, samples=20, should_stop=stop_closure)
                reports[name]['alias_best'] = alias_evaluation(model, bank[0].vehicles, schema, stop_closure)
                reports[name]['best_training_update'] = best_updates[name]
                reports[name]['optimization'] = totals[name]
                save(name, 'best_training.pt', best_updates[name], True)
                committed = load_probe_checkpoint(checkpoints / name / 'best_training.pt')
                if any(not torch.equal(t.to(best_states[name][k].device), best_states[name][k]) for k, t in committed['model_state'].items()):
                    raise ValueError('Published best weights differ')
            summary.update(status='paired_update_limit' if updates == MAX_PAIRS else 'partial_time_limit',
                complete=updates == MAX_PAIRS, evaluations_complete=True, arms=reports,
                exact_reference_total=542, comparison_result='pending_safety')
            log('training_finished', paired_updates=updates,
                final={n: r['final']['total_tardiness'] for n, r in reports.items()})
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
                    atomic_json(results / 'safety_audit.json', dict(unchanged=True,
                        protected_manifest_files=1321, formal_source_files=154, parent_manifest_files=21,
                        frozen_data_files=2223, old_formal_artifacts=len(before['old_artifacts']),
                        prior_probe_files=len(prior_after), frozen_data_hash=after['data_hash'],
                        source_after_sha256=sha(snapshots / 'source_after.json')))
                    summary.update(safety_verified=True, formal_data_modified=False)
                except BaseException as error:
                    safety_error = error
                    summary.update(complete=False, safety_verified=False, formal_data_modified=None,
                        safety_error=f'{type(error).__name__}: {error}')
                    if primary_error is None:
                        summary['status'] = 'safety_failed'
                    atomic_json(results / 'safety_audit.json', dict(unchanged=False, error=summary['safety_error']))
                if 'arms' in summary:
                    summary['comparison_result'] = comparison_gate(summary['arms']['control'], summary['arms']['count'],
                        paired_updates=summary['paired_updates_completed'], safety=summary['safety_verified'])
                summary['elapsed_seconds'] = budget.elapsed_seconds()
                atomic_json(results / 'summary.json', summary)
                log('closure_checks', status=summary['status'], safety_verified=summary['safety_verified'])
            except BaseException as error:
                closure_error = error
                closure_errors.append(f'{type(error).__name__}: {error}')
                summary['complete'] = False
                if primary_error is None:
                    summary['status'] = 'closure_failed'
            finally:
                # Neither a failed write nor broken stdout may leave the clock open.
                try:
                    budget.close_session()
                except BaseException as error:
                    closure_error = closure_error or error
                    closure_errors.append(f'{type(error).__name__}: {error}')
                    summary.update(complete=False, status='closure_failed')
            summary['elapsed_seconds'] = budget.elapsed_seconds()
            if closure_errors:
                summary['closure_errors'] = closure_errors
                summary['comparison_result'] = 'closure_failed'
            if budget.expired():
                summary.update(status='closure_budget_exceeded', complete=False, comparison_result='partial')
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
