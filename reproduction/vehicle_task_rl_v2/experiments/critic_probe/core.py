"""Pure contracts for the critic probe, independent of training machinery."""
from collections import Counter
import random

import numpy as np


def freeze_for_critic(model):
    baseline = {}
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith('critic.'))
        parameter.grad = None
    for name, tensor in model.state_dict().items():
        if not name.startswith('critic.'):
            baseline[name] = tensor.detach().cpu().clone()
    return baseline


def assert_frozen(model, baseline):
    import torch
    actual = {n: t for n, t in model.state_dict().items() if not n.startswith('critic.')}
    if set(actual) != set(baseline) or any(not torch.equal(t.cpu(), baseline[n]) for n, t in actual.items()):
        raise ValueError('Frozen actor/encoder changed')
    if any(p.requires_grad or p.grad is not None for n, p in model.named_parameters() if not n.startswith('critic.')):
        raise ValueError('Frozen actor/encoder gradient enabled')


def split_training_days(instances, seed=20261006):
    groups = {n: [] for n in (60, 80, 100)}
    ids = set()
    for item in instances:
        if getattr(item.split, 'value', item.split) != 'train':
            raise ValueError('Only the formal training pool may be split')
        if item.instance_id in ids or item.n_tasks not in groups:
            raise ValueError('Duplicate day or unsupported scale')
        ids.add(item.instance_id)
        groups[item.n_tasks].append(item.instance_id)
    if any(len(group) != 100 for group in groups.values()):
        raise ValueError('Expected 100 training days at each of 60/80/100 tasks')
    rng = random.Random(seed)
    result = {'fit': [], 'diagnostic': []}
    for group in groups.values():
        group.sort()
        rng.shuffle(group)
        result['fit'].extend(group[:80])
        result['diagnostic'].extend(group[80:])
    return result


def monte_carlo_returns(rewards, dones):
    rewards = np.asarray(rewards, dtype=np.float64)
    dones = np.asarray(dones, dtype=bool)
    if rewards.ndim != 1 or rewards.size == 0 or rewards.shape != dones.shape:
        raise ValueError('Invalid trajectory shape')
    if not np.isfinite(rewards).all() or not dones[-1]:
        raise ValueError('Nonfinite or incomplete trajectory')
    result = np.empty_like(rewards)
    tail = 0.
    for i in range(len(rewards) - 1, -1, -1):
        if dones[i]:
            tail = 0.
        tail = rewards[i] + tail
        result[i] = tail
    if not np.isfinite(result).all():
        raise ValueError('Return overflow')
    return result


def day_weights(day_ids):
    counts = Counter(day_ids)
    if not counts:
        raise ValueError('Empty day pool')
    return np.asarray([len(day_ids) / (len(counts) * counts[x]) for x in day_ids])


def evaluate_values(targets, predictions, day_ids, scales):
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    scales = np.asarray(scales)
    if targets.ndim != 1 or not (len(targets) == len(predictions) == len(day_ids) == len(scales)):
        raise ValueError('Metric input shapes disagree')
    if not np.isfinite(targets).all() or not np.isfinite(predictions).all():
        raise ValueError('Nonfinite metric input')
    w = day_weights(day_ids)
    residual = predictions - targets
    mean = lambda a: float(np.mean(w * a))
    variance = mean((targets - mean(targets)) ** 2)
    residual_variance = mean((residual - mean(residual)) ** 2)
    result = {'weighted_mse': mean(residual ** 2), 'bias': mean(residual),
              'target_variance': variance,
              'weighted_explained_variance': None if variance <= 1e-12 else 1 - residual_variance / variance,
              'days': len(set(day_ids)), 'states': len(targets), 'per_scale': {}}
    for scale in sorted(set(scales.tolist())):
        selected = np.flatnonzero(scales == scale)
        result['per_scale'][str(scale)] = _scale_values(targets[selected], predictions[selected],
                                                       [day_ids[i] for i in selected])
    return result


def _scale_values(targets, predictions, ids):
    w = day_weights(ids)
    mu = float(np.mean(w * targets))
    return {'weighted_mse': float(np.mean(w * (predictions - targets) ** 2)),
            'target_variance': float(np.mean(w * (targets - mu) ** 2)),
            'days': len(set(ids)), 'states': len(ids)}


def evaluate_gate(before, after, constant, *, safety_ok, complete):
    if not complete:
        return {'status': 'partial', 'reason': 'Diagnostic not complete'}
    if not safety_ok:
        return {'status': 'failed', 'reason': 'Safety verification failed'}
    baseline = min(before['weighted_mse'], constant['weighted_mse'])
    if baseline <= 1e-12 or after['target_variance'] <= 1e-12:
        return {'status': 'inconclusive', 'reason': 'Degenerate baseline or targets'}
    required = {'60', '80', '100'}
    if any(set(x['per_scale']) != required for x in (before, after, constant)):
        return {'status': 'failed', 'reason': 'Missing scale'}
    improvement = 1 - after['weighted_mse'] / baseline
    scale_ok = all(after['per_scale'][n]['weighted_mse'] <= min(before['per_scale'][n]['weighted_mse'],
                   constant['per_scale'][n]['weighted_mse']) for n in required)
    ev = after['weighted_explained_variance']
    passed = improvement >= .1 - 1e-12 and ev is not None and ev > 0 and scale_ok
    return {'status': 'passed' if passed else 'failed', 'mse_reduction': improvement,
            'per_scale_not_worse': scale_ok, 'reason': 'Fixed heldout gate'}
