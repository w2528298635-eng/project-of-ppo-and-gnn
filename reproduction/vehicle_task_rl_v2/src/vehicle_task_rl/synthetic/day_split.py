"""Outcome-blind joint-template holdout with explicit coverage diagnostics."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations
import math

import numpy as np

from .schema import Template
from .templates import joint_key, stable_hash

SPLITS = ('train', 'validation', 'test')


@dataclass(frozen=True)
class TemplatePools:
    pools: dict[str, tuple[Template, ...]]
    category_weights: dict[str, float]
    unsupported_layers: tuple[tuple[str, float, str], ...]
    summary: dict


def build_template_pools(templates: tuple[Template, ...], loaded_minutes: dict[str, float],
                         seed: int) -> TemplatePools:
    if (len({t.template_id for t in templates}) != len(templates) or
            len({joint_key(asdict(t)) for t in templates}) != len(templates)):
        raise ValueError('duplicate template id or joint key')
    if not templates or any(t.frequency <= 0 for t in templates):
        raise ValueError('empty or invalid template frequency')
    if any(t.template_id not in loaded_minutes or
           not math.isfinite(loaded_minutes[t.template_id]) or loaded_minutes[t.template_id] < 0
           for t in templates):
        raise ValueError('missing or invalid loaded route minutes')
    categories = sorted({t.required_category for t in templates})
    frequency = Counter()
    strata = defaultdict(list)
    for t in templates:
        frequency[t.required_category] += t.frequency
        strata[(t.required_category, t.minimum_tonnage, t.business_subtype)].append(t)
    category_weights = {c: frequency[c] / sum(frequency.values()) for c in categories}
    quartiles = np.quantile([loaded_minutes[t.template_id] for t in templates], [.25, .5, .75])
    dimensions = {t.template_id: (('tonnage', t.minimum_tonnage),
                                 ('business', t.business_subtype),
                                 ('route', int(np.searchsorted(quartiles, loaded_minutes[t.template_id]))))
                  for t in templates}
    targets = defaultdict(Counter)
    for t in templates:
        for d in dimensions[t.template_id]:
            targets[t.required_category][d] += t.frequency
    pools = {s: [] for s in SPLITS}
    unsupported = []

    dimension_keys = {c: sorted(targets[c]) for c in categories}
    expected = {c: np.asarray([targets[c][d] / frequency[c] for d in dimension_keys[c]]) for c in categories}
    vectors = {t.template_id: np.asarray([t.frequency if d in dimensions[t.template_id] else 0.
                                          for d in dimension_keys[t.required_category]]) for t in templates}
    masses = {(s, c): 0. for s in SPLITS for c in categories}
    totals = {(s, c): np.zeros(len(dimension_keys[c])) for s in SPLITS for c in categories}

    def deviation(category, mass, values):
        return float(np.sum((values / mass - expected[category]) ** 2)) if mass else 100.

    def add(s, t):
        pools[s].append(t)
        masses[s, t.required_category] += t.frequency
        totals[s, t.required_category] += vectors[t.template_id]

    for layer, rows in sorted(strata.items()):
        rows = sorted(rows, key=lambda t: (-t.frequency, stable_hash((seed, t.template_id))))
        if len(rows) < 3:
            for t in rows:
                add('train', t)
            unsupported.append(layer)
            continue
        hold = max(1, round(len(rows) * .1))
        quotas = dict(zip(SPLITS, (len(rows) - 2 * hold, hold, hold)))
        used = Counter()
        for t in rows:
            available = [s for s in SPLITS if used[s] < quotas[s]]
            # Greedy normalized frequency/business/route deviation, constrained
            # by each layer's count quotas, never by scheduling outcomes.
            choice = min(available, key=lambda s: (
                deviation(t.required_category, masses[s, t.required_category] + t.frequency,
                          totals[s, t.required_category] + vectors[t.template_id]) -
                deviation(t.required_category, masses[s, t.required_category], totals[s, t.required_category]),
                used[s] / quotas[s], SPLITS.index(s)))
            add(choice, t)
            used[choice] += 1

    swaps = 0
    tonnage_columns = {c: [i for i, d in enumerate(dimension_keys[c]) if d[0] == 'tonnage']
                       for c in categories}

    def constraint_score(category, changed=None):
        proportions = []
        for s in SPLITS:
            mass, values = (changed[s] if changed and s in changed else
                            (masses[s, category], totals[s, category]))
            proportions.append(values[tonnage_columns[category]] / mass if mass else
                               np.zeros(len(tonnage_columns[category])))
        gaps = np.ptp(np.asarray(proportions), axis=0)
        excess = np.maximum(gaps - .1, 0.)
        return int(np.sum(excess > 1e-12)), float(np.sum(excess ** 2))

    # Best improving within-layer swap; finite 100-round cap is part of contract.
    for _ in range(100):
        best = None
        constraints = {c: constraint_score(c) for c in categories}
        violated = sum(v[0] for v in constraints.values())
        excess = sum(v[1] for v in constraints.values())
        current_key = (violated, round(excess, 12), 0.)
        for layer in sorted(strata):
            if layer in unsupported:
                continue
            category = layer[0]
            for a, b in combinations(SPLITS, 2):
                aa = [t for t in pools[a] if (t.required_category, t.minimum_tonnage, t.business_subtype) == layer]
                bb = [t for t in pools[b] if (t.required_category, t.minimum_tonnage, t.business_subtype) == layer]
                for ta in aa:
                    for tb in bb:
                        # Equal-feature/frequency swaps cannot improve this metric.
                        if ta.frequency == tb.frequency and dimensions[ta.template_id] == dimensions[tb.template_id]:
                            continue
                        mass_delta = tb.frequency - ta.frequency
                        vector_delta = vectors[tb.template_id] - vectors[ta.template_id]
                        value = (deviation(category, masses[a, category] + mass_delta, totals[a, category] + vector_delta)
                                 + deviation(category, masses[b, category] - mass_delta, totals[b, category] - vector_delta)
                                 - deviation(category, masses[a, category], totals[a, category])
                                 - deviation(category, masses[b, category], totals[b, category]))
                        new_constraint = constraint_score(category, {
                            a: (masses[a, category] + mass_delta, totals[a, category] + vector_delta),
                            b: (masses[b, category] - mass_delta, totals[b, category] - vector_delta)})
                        # Hard specification balance first; business/route objectives
                        # may not buy an improvement by breaking a satisfied gate.
                        objective = (violated - constraints[category][0] + new_constraint[0],
                                     round(excess - constraints[category][1] + new_constraint[1], 12),
                                     round(value, 12))
                        key = (*objective, a, b, ta.template_id, tb.template_id)
                        if objective < current_key and (best is None or key < best[0]):
                            best = key, (a, b, ta, tb, mass_delta, vector_delta)
        if best is None:
            break
        a, b, ta, tb, mass_delta, vector_delta = best[1]
        category = ta.required_category
        pools[a][pools[a].index(ta)] = tb
        pools[b][pools[b].index(tb)] = ta
        masses[a, category] += mass_delta
        masses[b, category] -= mass_delta
        totals[a, category] += vector_delta
        totals[b, category] -= vector_delta
        swaps += 1
    shares = {}
    missing = []
    gaps = []
    for category in categories:
        shares[category] = {}
        for s in SPLITS:
            rows = [t for t in pools[s] if t.required_category == category]
            mass = sum(t.frequency for t in rows)
            if not mass and s != 'train':
                missing.append(category)
            tonnage = Counter()
            for t in rows:
                tonnage[str(t.minimum_tonnage)] += t.frequency
            shares[category][s] = {k: v / mass for k, v in tonnage.items()} if mass else {}
        for ton in {str(t.minimum_tonnage) for t in templates if t.required_category == category}:
            values = [shares[category][s].get(ton, 0.) for s in SPLITS]
            if max(values) - min(values) > .1 + 1e-12:
                gaps.append({'category': category, 'tonnage': ton, 'gap': max(values) - min(values)})
    summary = {'passed': not missing and not gaps, 'seed': seed, 'swaps': swaps,
               'missing_holdout_categories': sorted(set(missing)), 'specification_gaps': gaps,
               'specification_shares': shares,
               'template_counts': {s: len(p) for s, p in pools.items()},
               'frequency_totals': {s: sum(t.frequency for t in p) for s, p in pools.items()},
               'unsupported_layers': [list(x) for x in unsupported],
               'algorithm': 'layer-count-quota-specification-priority-business-route-100-swaps-v2'}
    return TemplatePools({s: tuple(sorted(p, key=lambda t: t.template_id)) for s, p in pools.items()},
                         category_weights, tuple(unsupported), summary)
