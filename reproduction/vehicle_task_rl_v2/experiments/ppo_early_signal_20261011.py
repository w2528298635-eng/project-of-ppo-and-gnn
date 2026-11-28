"""Early difficult-day action feedback on the frozen TRAIN panel."""
import math

import numpy as np

HARD_DAYS = (
    'train-60-001',
    'train-80-001', 'train-80-002', 'train-80-003',
    'train-100-000', 'train-100-001', 'train-100-002', 'train-100-003',
)


def selected_steps(n):
    if type(n) is not int or n not in (60, 80, 100):
        raise ValueError('Only frozen TRAIN scales are allowed')
    return (0, n // 20, n // 10)


def screen_pairs(rows):
    expected = {(day, step) for day in HARD_DAYS
                for step in selected_steps(int(day.split('-')[1]))}
    if type(rows) is not list or len(rows) != len(expected):
        raise ValueError('Exactly 24 complete early TRAIN pairs required')
    keys = set()
    informative = []
    for row in rows:
        if type(row) is not dict or row.get('complete') is not True:
            raise ValueError('Incomplete pair')
        day, scale, step = row.get('instance_id'), row.get('scale'), row.get('step')
        if (type(day) is not str or type(scale) is not int or type(step) is not int
                or day not in HARD_DAYS or scale != int(day.split('-')[1])
                or step not in selected_steps(scale) or (day, step) in keys):
            raise ValueError('Foreign or duplicate TRAIN pair')
        original, alternative = row.get('original_tardiness'), row.get('alternative_tardiness')
        if (type(original) not in (int, float) or type(alternative) not in (int, float)
                or not math.isfinite(original) or not math.isfinite(alternative)
                or original < 0 or alternative < 0):
            raise ValueError('Finite nonnegative pair costs required')
        keys.add((day, step))
        if abs(alternative - original) > 1e-6:
            informative.append((day, scale))
    if keys != expected:
        raise ValueError('Frozen TRAIN pair panel differs')
    days = {day for day, _ in informative}
    scales = {scale for _, scale in informative}
    return dict(passed=len(informative) >= 6 and len(days) >= 4 and len(scales) >= 2,
                pairs_completed=24, non_tie_pairs=len(informative),
                informative_days=len(days), informative_scales=len(scales),
                hard_days=list(HARD_DAYS), train_only=True)


def paired_advantage(original_tardiness, alternative_tardiness, *, scale):
    if (any(type(x) not in (int, float) or not math.isfinite(x) for x in
            (original_tardiness, alternative_tardiness, scale)) or
            original_tardiness < 0 or alternative_tardiness < 0 or scale <= 0):
        raise ValueError('Finite nonnegative costs and positive scale required')
    return (alternative_tardiness - original_tardiness) / scale


def replace_advantages(buffer, replacements):
    values = np.asarray(buffer.advantages)
    returns = np.asarray(buffer.returns)
    if (values.ndim != 1 or returns.shape != values.shape or
            not np.isfinite(values).all() or not np.isfinite(returns).all() or
            type(replacements) is not dict):
        raise ValueError('Finite completed rollout and replacements required')
    changed = values.copy()
    for index, advantage in replacements.items():
        if (type(index) is not int or not 0 <= index < len(changed) or
                type(advantage) not in (int, float) or not math.isfinite(advantage)):
            raise ValueError('Finite indexed advantage required')
        changed[index] = advantage
    buffer.advantages = changed
    return len(replacements)


def inject_advantages(buffer, days, rows, oracle, *, scale):
    """Replace only actor signals; the frozen oracle supplies paired costs."""
    if len(days) != len(rows) or not days or not callable(oracle):
        raise ValueError('Complete aligned day rows and oracle required')
    offset, replacements, evidence = 0, {}, []
    for day, row in zip(days, rows):
        n = day.n_tasks
        actions = row.get('actions', [])
        segment = buffer.entries[offset:offset+n]
        if (day.instance_id != row.get('instance_id') or
                type(day.instance_id) is not str or not day.instance_id.startswith('train-') or
                row.get('complete') is not True or len(actions) != n or len(segment) != n or
                any(e.instance.instance_id != day.instance_id or
                    tuple(e.action_pair) != tuple(actions[s]) or e.done != (s == n-1)
                    for s, e in enumerate(segment))):
            raise ValueError('Complete aligned TRAIN trajectory required')
        if day.instance_id in HARD_DAYS:
            for step in selected_steps(n):
                pair = oracle(day, [tuple(x) for x in actions[:step]],
                              tuple(actions[step]), step)
                signal = paired_advantage(pair['original_tardiness'],
                                          pair['alternative_tardiness'], scale=scale)
                replacements[offset+step] = signal
                evidence.append({**pair, 'instance_id': day.instance_id,
                                 'step': step, 'actor_raw_advantage': signal})
        offset += n
    if offset != len(buffer.entries):
        raise ValueError('Unexpected extra trajectory states')
    replace_advantages(buffer, replacements)
    return evidence
