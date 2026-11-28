"""Readonly action-regret and current-policy/GAE diagnostics for frozen tiny days.

Optimal continuations are evaluation references only, never value-learning
targets. No optimizer, checkpoint writer, or training entrypoint exists here.
"""
from __future__ import annotations

import copy
from functools import lru_cache
import itertools
import math
from numbers import Integral

import numpy as np
import torch
from torch.distributions import Categorical

from experiments.critic_probe.trajectory import REWARD_SCALE
from experiments.tiny_overfit_probe_20261006 import eligible, new_env
from vehicle_task_rl.algorithms.ppo import compute_gae
from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template


def _deadline(should_stop):
    if should_stop():
        raise TimeoutError('Incomplete diagnostic discarded')


def _pair(action):
    if (not isinstance(action, (tuple, list)) or len(action) != 2 or
            any(isinstance(x, bool) or not isinstance(x, Integral) for x in action)):
        raise ValueError('Action must be a pair of integer indices')
    return tuple(map(int, action))


class ContinuationOracle:
    """Exact absolute final cost conditional on two fixed ordered route prefixes."""

    def __init__(self, day, should_stop=lambda: False):
        if not 1 <= day.n_tasks <= 8:
            raise ValueError('Exact continuation is bounded to one through eight tasks')
        self.day, self.should_stop = day, should_stop
        self.vehicles = tuple(eligible(day))
        initial = np.asarray(day.initial_empty_min, dtype=float)
        successor = np.asarray(day.successor_empty_min, dtype=float)
        if (initial.shape != (len(day.vehicles), day.n_tasks) or
                successor.shape != (day.n_tasks, day.n_tasks) or
                not np.isfinite(initial).all() or not np.isfinite(successor).all() or
                (initial < 0).any() or (successor < 0).any()):
            raise ValueError('Invalid travel matrix')
        processing = [t.processing_min for t in day.tasks]
        if any(not math.isfinite(x) or x <= 0 for x in processing) or any(
                not math.isfinite(t.due_min) for t in day.tasks):
            raise ValueError('Invalid processing or due time')
        self.horizon_bound = day.n_tasks * (max(processing) + max(initial.max(), successor.max()))
        if self.horizon_bound > 720:
            raise ValueError('Cannot prove all compatible route orders meet the 720-minute horizon')

        @lru_cache(None)
        def route(vehicle, tasks):
            if not tasks:
                return 0., 0.
            cost, finish = route(vehicle, tasks[:-1])
            task = tasks[-1]
            empty = (day.initial_empty_min[vehicle][task] if len(tasks) == 1
                     else day.successor_empty_min[tasks[-2]][task])
            finish += empty + day.tasks[task].processing_min
            return cost + max(0., finish - day.tasks[task].due_min), finish

        self._route = route

    def solve(self, prefix):
        _deadline(self.should_stop)
        routes = {v: [] for v in self.vehicles}
        used = set()
        for raw_action in prefix:
            vehicle, task = _pair(raw_action)
            if vehicle not in routes or not 0 <= task < self.day.n_tasks or task in used:
                raise ValueError('Ineligible, out-of-range, or repeated prefix action')
            routes[vehicle].append(task)
            used.add(task)
        fixed = tuple(tuple(routes[v]) for v in self.vehicles)
        remaining = tuple(t for t in range(self.day.n_tasks) if t not in used)
        best = math.inf
        action_costs = {(v, t): math.inf for v in self.vehicles for t in remaining}
        count = 0
        for permutation in itertools.permutations(remaining):
            for split in range(len(remaining) + 1):
                count += 1
                if count % 4096 == 0:
                    _deadline(self.should_stop)
                tails = permutation[:split], permutation[split:]
                cost = sum(self._route(v, head + tail)[0]
                           for v, head, tail in zip(self.vehicles, fixed, tails))
                best = min(best, cost)
                # Either vehicle's first unassigned job may be the next action;
                # interleaving independent routes does not affect their timing.
                for v, tail in zip(self.vehicles, tails):
                    if tail:
                        action_costs[(v, tail[0])] = min(action_costs[(v, tail[0])], cost)
        _deadline(self.should_stop)
        if not math.isfinite(best) or any(not math.isfinite(x) for x in action_costs.values()):
            raise ValueError('Incomplete exact continuation')
        return {'minimum_total_tardiness': float(best), 'action_costs': action_costs}


def _policy(model, day, env, schema, template):
    graph = build_state_graph(day, env.observation(), schema, 5, template=template,
                              action_time_features=True)
    if not np.array_equal(graph.action_pairs, env.feasible_actions()):
        raise ValueError('Graph actions differ from protected environment')
    with torch.no_grad():
        logits, value = model(graph.to(next(model.parameters()).device))
    if not torch.isfinite(logits).all() or not torch.isfinite(value).all():
        raise ValueError('Nonfinite policy or value')
    return graph, logits, value


def _step(env, index):
    _, reward, done, info = env.step(index)
    if not math.isclose(-reward * REWARD_SCALE, float(info['tardiness_min']), abs_tol=1e-7):
        raise ValueError('Reward is not solely tardiness')
    return float(reward), bool(done)


def _replay(day, prefix, should_stop):
    env = new_env()
    env.reset(day)
    for action in prefix:
        _deadline(should_stop)
        pair = _pair(action)
        matches = np.flatnonzero(np.all(env.feasible_actions() == pair, axis=1))
        if len(matches) != 1:
            raise ValueError('Prefix action not feasible')
        _step(env, int(matches[0]))
    return env


def trace_greedy(model, day, schema, *, should_stop=lambda: False):
    oracle = ContinuationOracle(day, should_stop=should_stop)
    optimum = oracle.solve(())['minimum_total_tardiness']
    env = _replay(day, (), should_stop)
    template = build_state_graph_template(day, schema)
    prefix, steps = [], []
    incurred = 0.
    mode = model.training
    model.eval()
    try:
        while env.remaining_mask.any():
            _deadline(should_stop)
            row = oracle.solve(tuple(prefix))
            graph, logits, value = _policy(model, day, env, schema, template)
            pairs = [tuple(map(int, pair)) for pair in graph.action_pairs]
            if set(pairs) != set(row['action_costs']):
                raise ValueError('Protected actions differ from proven complete oracle actions')
            probabilities = torch.softmax(logits, dim=0).detach().cpu().double().numpy()
            chosen = int(torch.argmax(logits))
            action = pairs[chosen]
            regret = row['action_costs'][action] - row['minimum_total_tardiness']
            reward, done = _step(env, chosen)
            steps.append({'step': len(steps)+1, 'prefix': [list(a) for a in prefix],
                'selected_action': list(action), 'selected_probability': float(probabilities[chosen]),
                'immediate_tardiness': -reward * REWARD_SCALE, 'regret_min': float(regret),
                'optimal_remaining_tardiness': row['minimum_total_tardiness'] - incurred,
                'critic_predicted_remaining_tardiness': -float(value) * REWARD_SCALE,
                'actions': [{'action': list(pair), 'probability': float(p),
                    'best_possible_final_tardiness': row['action_costs'][pair],
                    'best_possible_remaining_tardiness': row['action_costs'][pair] - incurred,
                    'is_optimal_action': math.isclose(row['action_costs'][pair],
                        row['minimum_total_tardiness'], abs_tol=1e-7)}
                    for pair, p in zip(pairs, probabilities)]})
            prefix.append(action)
            incurred -= reward * REWARD_SCALE
        final = compute_metrics(env)
        regrets = sum(s['regret_min'] for s in steps)
        if (not done or final.makespan > 720 or
                not math.isclose(regrets, final.total_tardiness - optimum, abs_tol=1e-7)):
            raise ValueError('Completion or telescoping regret check failed')
        _deadline(should_stop)
        return {'instance_id': day.instance_id, 'exact_total_tardiness': optimum,
            'greedy_total_tardiness': float(final.total_tardiness), 'regret_sum': regrets,
            'first_positive_regret_step': next((s['step'] for s in steps if s['regret_min'] > 1e-7), None),
            'exact_continuation': True, 'horizon_bound': oracle.horizon_bound,
            'value_target': 'current stochastic policy, not optimal continuation', 'steps': steps}
    finally:
        model.train(mode)


def diagnose_case(model, day, schema, *, samples, seed, should_stop=lambda: False):
    """Attach stochastic-policy and actual GAE targets along a fixed greedy path.

    Conditional samples are restricted to positive optimal-continuation regret
    states. Identical state seeds enable paired downstream-return comparisons;
    each estimate remains a sample, never a complete policy-tree expectation.
    """
    result = trace_greedy(model, day, schema, should_stop=should_stop)
    for step in result['steps']:
        _deadline(should_stop)
        prefix = tuple(tuple(a) for a in step['prefix'])
        state_seed = seed + 1000 * step['step']
        step['policy_remaining'] = sample_policy_remaining(model, day, schema, prefix,
            samples=samples, seed=state_seed, should_stop=should_stop)
        step['critic_error_min'] = (step['critic_predicted_remaining_tardiness'] -
                                    step['policy_remaining']['mean_min'])
        if step['regret_min'] > 1e-7:
            for action in step['actions']:
                action['conditional_policy'] = sample_policy_remaining(model, day, schema, prefix,
                    samples=samples, seed=state_seed, first_action=tuple(action['action']),
                    should_stop=should_stop)
    _deadline(should_stop)
    result['policy_expectation_exact'] = False
    result['policy_samples_per_state'] = samples
    return result


def sample_policy_remaining(model, day, schema, prefix, *, samples, seed,
                            first_action=None, should_stop=lambda: False):
    if isinstance(samples, bool) or not isinstance(samples, Integral) or samples < 2:
        raise ValueError('At least two independent policy samples are required')
    _deadline(should_stop)
    start = _replay(day, prefix, should_stop)
    forced = None if first_action is None else _pair(first_action)
    if forced is not None and not any(tuple(map(int, a)) == forced for a in start.feasible_actions()):
        raise ValueError('Forced first action is not feasible at this prefix')
    template = build_state_graph_template(day, schema)
    device = next(model.parameters()).device
    devices = [device.index or 0] if device.type == 'cuda' else []
    mode = model.training
    costs, gae_costs = [], []
    try:
        model.eval()
        with torch.random.fork_rng(devices=devices):
            # torch.manual_seed also reseeds every CUDA generator, including
            # unrelated devices not captured by this fork. Seed only owners.
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            for _ in range(samples):
                _deadline(should_stop)
                env = copy.deepcopy(start)
                rewards, values, dones = [], [], []
                while env.remaining_mask.any():
                    _deadline(should_stop)
                    graph, logits, value = _policy(model, day, env, schema, template)
                    if forced is not None and not rewards:
                        matches = np.flatnonzero(np.all(graph.action_pairs == forced, axis=1))
                        if len(matches) != 1:
                            raise ValueError('Forced action absent from policy graph')
                        index = int(matches[0])
                    else:
                        index = int(Categorical(logits=logits).sample())
                    reward, done = _step(env, index)
                    rewards.append(reward)
                    values.append(float(value))
                    dones.append(done)
                final = compute_metrics(env)
                if final.makespan > 720 or int(env.remaining_mask.sum()) != 0:
                    raise ValueError('Policy sample did not complete within 720 minutes')
                costs.append(-sum(rewards) * REWARD_SCALE)
                if rewards:
                    _, returns = compute_gae(np.asarray(rewards), np.asarray(values),
                                             np.asarray(dones), gamma=1., gae_lambda=.95)
                    gae_costs.append(-float(returns[0]) * REWARD_SCALE)
                else:
                    gae_costs.append(0.)
            _deadline(should_stop)
        sd = float(np.std(costs, ddof=1))
        se = sd / math.sqrt(samples)
        mean = float(np.mean(costs))
        if not np.isfinite(costs).all() or not np.isfinite(gae_costs).all():
            raise ValueError('Nonfinite policy-return estimate')
        return {'sample_count': int(samples), 'mean_min': mean,
            'standard_deviation_min': sd, 'standard_error_min': se,
            'normal_approx_95_interval_min': [mean-1.96*se, mean+1.96*se],
            'gae_cost_to_go_mean_min': float(np.mean(gae_costs)),
            'gae_standard_error_min': float(np.std(gae_costs, ddof=1)/math.sqrt(samples)),
            'sample_costs_min': costs, 'sample_gae_costs_min': gae_costs,
            'exact': False, 'gamma': 1., 'gae_lambda': .95}
    finally:
        model.train(mode)
