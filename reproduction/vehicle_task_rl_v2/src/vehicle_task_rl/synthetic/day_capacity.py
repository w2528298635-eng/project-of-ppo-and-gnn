"""Finite training-only small-fleet calibration; never changes order physics."""
from collections import defaultdict
from dataclasses import replace
import math

from vehicle_task_rl.baselines import ect_reference
from vehicle_task_rl.domain import DailyInstance, Vehicle
from .audit import write_json
from .budget import RunBudget
from .day_settings import DayDataSettings


def _selection(pilots, vehicles):
    if not pilots or not vehicles or len({v.vehicle_id for v in vehicles}) != len(vehicles):
        raise ValueError('empty pilots/fleet or duplicate vehicle')
    loads = defaultdict(float)
    layers = sorted({(t.required_category, t.minimum_tonnage) for p in pilots for t in p.tasks})
    for category, threshold in layers:
        loads[category, threshold] = sum(t.processing_min for p in pilots for t in p.tasks
                                         if t.required_category == category and t.minimum_tonnage >= threshold) / len(pilots)
    layers = [layer for layer in layers if loads[layer] > 0]
    if any(not math.isfinite(x) or x < 0 for x in loads.values()):
        raise ValueError('invalid pilot work load')
    if any(not any(v.category == c and v.tonnage >= t for v in vehicles) for c, t in layers):
        raise ValueError('no compatible vehicle for pilot layer')
    selected, trace = [], []

    def score(v):
        candidate = selected + [v]
        bounds, uncovered = [], 0
        for c, threshold in layers:
            count = sum(x.category == c and x.tonnage >= threshold for x in candidate)
            if count:
                bounds.append(loads[c, threshold] / count)
            else:
                uncovered += 1
        covered = [t for c, t in layers if c == v.category and v.tonnage >= t]
        extra = v.tonnage - min(covered) if covered else v.tonnage
        return uncovered, max(bounds, default=0.), sum(bounds), extra, v.vehicle_id

    while len(selected) < len(vehicles):
        choice = min((v for v in vehicles if v not in selected), key=score)
        reason = score(choice)
        selected.append(choice)
        trace.append({'step': len(selected), 'vehicle_id': choice.vehicle_id,
                      'category': choice.category, 'tonnage': choice.tonnage,
                      'score': list(reason)})
    return tuple(selected), trace, [{'category': c, 'threshold': t, 'load_min': loads[c, t]} for c, t in layers]


def select_fleet_sequence(pilots: tuple[DailyInstance, ...], vehicles: tuple[Vehicle, ...]) -> tuple[Vehicle, ...]:
    return _selection(pilots, vehicles)[0]


def with_fleet(instance: DailyInstance, fleet: tuple[Vehicle, ...]) -> DailyInstance:
    indices = {v.vehicle_id: i for i, v in enumerate(instance.vehicles)}
    if any(v.vehicle_id not in indices or instance.vehicles[indices[v.vehicle_id]] != v for v in fleet):
        raise ValueError('candidate fleet must contain unchanged real vehicles')
    return replace(instance, vehicles=fleet,
                   initial_empty_min=tuple(instance.initial_empty_min[indices[v.vehicle_id]] for v in fleet))


def calibrate_fleets(pilots_by_scale: dict[int, tuple[DailyInstance, ...]],
                     vehicles: tuple[Vehicle, ...], settings: DayDataSettings,
                     budget: RunBudget) -> dict[int, tuple[Vehicle, ...]]:
    if set(pilots_by_scale) != set(settings.task_counts) or any(len(p) != 20 for p in pilots_by_scale.values()):
        raise ValueError('capacity requires twenty pilots per scale')
    report = {'passed': False, 'combinations': [], 'selections': {}, 'ect_calls': 0}
    report_path = budget.path.parent / 'capacity_results.json'
    chosen = {}
    try:
        for scale in settings.task_counts:
            pilots = pilots_by_scale[scale]
            if any(p.split.value != 'train' for p in pilots):
                raise ValueError('capacity calibration may use train only')
            sequence, trace, loads = _selection(pilots, vehicles)
            report['selections'][str(scale)] = {'trace': trace, 'layer_loads': loads}
            for count in settings.fleet_sizes:
                if count > len(sequence):
                    raise ValueError('unavailable candidate fleet size')
                candidate = tuple(sorted(sequence[:count], key=lambda v: v.vehicle_id))
                results = []
                for pilot in pilots:
                    if budget.expired() or report['ect_calls'] >= 300:
                        raise TimeoutError('capacity cumulative budget or ECT call limit exhausted')
                    day = with_fleet(pilot, candidate)
                    compatible = all(any(v.category == t.required_category and v.tonnage >= t.minimum_tonnage
                                         for v in candidate) for t in day.tasks)
                    if compatible:
                        schedule = ect_reference(day)
                        report['ect_calls'] += 1
                        results.append({'instance_id': day.instance_id, 'compatible': True,
                                        'makespan': schedule.makespan,
                                        'passed': schedule.makespan <= settings.ect_limit_min,
                                        'assignments': schedule.assignments, 'completion_min': schedule.completion_min})
                    else:
                        results.append({'instance_id': day.instance_id, 'compatible': False, 'passed': False})
                passing = sum(row['passed'] for row in results)
                report['combinations'].append({'scale': scale, 'fleet_count': count,
                                               'vehicle_ids': [v.vehicle_id for v in candidate],
                                               'passing': passing, 'results': results})
                write_json(report_path, report)
                if passing >= 18 and all(row['compatible'] for row in results):
                    chosen[scale] = candidate
                    break
            if scale not in chosen:
                raise ValueError(f'no candidate fleet passes capacity for scale {scale}')
        if budget.expired():
            raise TimeoutError('capacity budget exhausted before full completion')
        report['passed'] = True
        report['chosen_vehicle_ids'] = {str(n): [v.vehicle_id for v in f] for n, f in chosen.items()}
        return chosen
    except (ValueError, TimeoutError) as exc:
        report['error'] = str(exc)
        raise
    finally:
        report['elapsed_seconds'] = budget.elapsed_seconds()
        write_json(report_path, report)
