"""Correlated business sampling without inventing joint routes or specifications."""
from collections import defaultdict
from dataclasses import dataclass
import math

from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from .day_settings import DayDataSettings
from .generation import RouteTable, handling_minutes, rng_for
from .schema import Template


@dataclass(frozen=True)
class SampledOrders:
    templates: tuple[Template, ...]
    batch_ids: tuple[str | None, ...]


def sample_orders(pool: tuple[Template, ...], category_weights: dict[str, float],
                  count: int, seed: int, *, batch_fraction: float = .5,
                  batch_size_range: tuple[int, int] = (3, 6)) -> SampledOrders:
    if count <= 0 or not category_weights or any(not math.isfinite(w) or w <= 0 for w in category_weights.values()):
        raise ValueError('invalid sampling count or weights')
    if not math.isclose(sum(category_weights.values()), 1., abs_tol=1e-12):
        raise ValueError('category weights must sum to one')
    if not 0 <= batch_fraction <= 1 or not 3 <= batch_size_range[0] <= batch_size_range[1] <= 6:
        raise ValueError('invalid batch contract')
    r = rng_for(seed, 'day_order_sampling')
    quotas = {c: math.floor(count * w) for c, w in category_weights.items()}
    for c in sorted(quotas, key=lambda c: (-(count * category_weights[c] - quotas[c]), c))[:count - sum(quotas.values())]:
        quotas[c] += 1
    entries = []
    for category, quota in sorted(quotas.items()):
        rows = sorted((t for t in pool if t.required_category == category), key=lambda t: t.template_id)
        if not rows or any(t.frequency <= 0 for t in rows):
            raise ValueError(f'no evaluable templates for {category}')
        groups = defaultdict(list)
        for t in rows:
            groups[(t.business_subtype, t.destination_id, t.required_category)].append(t)
        group_rows = [groups[k] for k in sorted(groups)]
        remaining = round(quota * batch_fraction)
        batch_number = 0
        while remaining >= batch_size_range[0]:
            size = r.randint(batch_size_range[0], min(batch_size_range[1], remaining))
            group = r.choices(group_rows, weights=[sum(t.frequency for t in g) for g in group_rows], k=1)[0]
            batch = f'{category}-batch-{batch_number:03d}'
            entries.extend((t, batch) for t in r.choices(group, weights=[t.frequency for t in group], k=size))
            remaining -= size
            batch_number += 1
        independent = quota - sum(t.required_category == category for t, _ in entries)
        entries.extend((t, None) for t in r.choices(rows, weights=[t.frequency for t in rows], k=independent))
    r.shuffle(entries)
    return SampledOrders(tuple(t for t, _ in entries), tuple(b for _, b in entries))


def make_base_day(sampled: SampledOrders, fleet: tuple[Vehicle, ...], table: RouteTable,
                  settings: DayDataSettings, *, instance_id: str, split: str) -> DailyInstance:
    if len(sampled.templates) != len(sampled.batch_ids) or not fleet:
        raise ValueError('sample alignment or empty fleet')
    tasks = []
    for i, t in enumerate(sampled.templates):
        tid = f'{instance_id}-order-{i:04d}'
        load, unload = handling_minutes(settings.seed, instance_id, tid, t.required_category, settings.handling_ranges)
        tasks.append(Task(tid, tid, t.task_type, t.required_category, t.minimum_tonnage,
                          t.origin_lon, t.origin_lat, t.destination_lon, t.destination_lat,
                          load, table.time((t.origin_lon, t.origin_lat), (t.destination_lon, t.destination_lat)), unload))
    initial = tuple(tuple(table.time((v.initial_lon, v.initial_lat), (t.origin_lon, t.origin_lat))
                          for t in tasks) for v in fleet)
    successor = tuple(tuple(0. if i == j else table.time((a.destination_lon, a.destination_lat),
                                                         (b.origin_lon, b.origin_lat))
                            for j, b in enumerate(tasks)) for i, a in enumerate(tasks))
    return DailyInstance(instance_id, DatasetSplit(split), fleet, tuple(tasks), initial, successor, 1.)
