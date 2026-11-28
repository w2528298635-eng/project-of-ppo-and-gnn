"""Independent day-v2 gates and sealed-file verification before trusting pickle."""
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from vehicle_task_rl.baselines import ect_reference
from vehicle_task_rl.env.day_guard import DayCertificate, replay_remaining
from vehicle_task_rl.routing.cache import load_routing_cache
from vehicle_task_rl.routing.road_network import RoadNetwork
from .audit import validate_instance, write_json
from .schema import AuditReport, Template
from .sources import hash_inputs
from .templates import load_vehicles, stable_hash


def checked_path(root: Path, relative: str) -> Path:
    root = Path(root).resolve()
    if Path(relative).is_absolute():
        raise ValueError('dataset path must be relative')
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError('dataset path escapes root')
    return path


def validate_day_instance(instance, certificate, *, horizon_min, ect_limit_min):
    issues = []
    flat = [j for q in certificate.vehicle_orders for j in q]
    if sorted(flat) != list(range(instance.n_tasks)):
        issues.append('certificate_coverage')
    try:
        finish = replay_remaining(instance, np.zeros(len(instance.vehicles)),
                                  np.full(len(instance.vehicles), -1), certificate)
        if max(finish, default=0.) > horizon_min:
            issues.append('day_horizon')
        ect = ect_reference(instance)
        if not math.isfinite(ect.makespan) or ect.makespan > ect_limit_min:
            issues.append('ect_capacity')
        expected = [[] for _ in instance.vehicles]
        for v, j in ect.assignments:
            expected[v].append(j)
        if tuple(map(tuple, expected)) != certificate.vehicle_orders:
            issues.append('certificate_not_original_ect')
    except (ValueError, IndexError) as exc:
        issues.append(f'certificate_invalid:{exc}')
    return issues


def day_difficulty_gate(rows: pd.DataFrame) -> AuditReport:
    issues = []
    required = {'instance_id', 'task_count', 'policy', 'total_tardiness', 'makespan',
                'all_tasks_completed', 'day_feasible', 'mode'}
    if not required <= set(rows):
        return AuditReport(False, ('pilot_columns',), (), {}, stable_hash({'columns': sorted(rows.columns)}))
    data = rows[rows['mode'] == 'guarded'].copy()
    raw = rows[rows['mode'] == 'raw_diagnostic'].copy()
    for label, frame in (('guarded', data), ('raw_diagnostic', raw)):
        if (len(frame) != 180 or frame.duplicated(['instance_id', 'policy']).any() or
                set(frame.policy) != {'ect', 'edd', 'min_slack'} or frame.instance_id.nunique() != 60 or
                frame.groupby('task_count').instance_id.nunique().to_dict() != {60: 20, 80: 20, 100: 20}):
            issues.append(f'{label}_pilot_coverage')
        if (not np.isfinite(frame[['total_tardiness', 'makespan']].to_numpy()).all() or
                (frame[['total_tardiness', 'makespan']] < 0).any().any() or
                not frame.all_tasks_completed.all()):
            issues.append(f'{label}_pilot_invalid')
    if not data.day_feasible.all() or (data.makespan > 720).any():
        issues.append('guarded_pilot_not_day_feasible')
    summary = {'guard_only_difficulty': False}
    if not issues:
        pivot = data.pivot(index='instance_id', columns='policy', values='total_tardiness')
        ect_positive = int((pivot.ect > 1e-6).sum())
        best = pivot[['edd', 'min_slack']].min(axis=1)
        best_positive = int((best > 1e-6).sum())
        if ect_positive < 30:
            issues.append('ect_nonzero_fraction_below_50pct')
        if best_positive < 12:
            issues.append('best_due_rule_nonzero_fraction_below_20pct')
        raw_pivot = raw.pivot(index='instance_id', columns='policy', values='total_tardiness')
        raw_finish = raw.pivot(index='instance_id', columns='policy', values='makespan')
        raw_due = raw_pivot[['edd', 'min_slack']].where(raw_finish[['edd', 'min_slack']] <= 720).min(axis=1)
        guard_only = bool(best_positive and ((raw_due[best > 1e-6] <= 1e-6).all()))
        if guard_only:
            issues.append('guard_only_difficulty')
        summary.update(ect_nonzero=ect_positive, best_due_nonzero=best_positive,
                       raw_best_due_nonzero=int((raw_due > 1e-6).sum()),
                       guard_only_difficulty=guard_only,
                       interpretation='启发式有拖期不等于最优解必有拖期；证书保护可能限制重排。')
    # Preserve an invalid-metrics report even when Inf cannot be serialized as
    # strict JSON; sanitization is for evidence hashing, never for acceptance.
    evidence = rows.replace([np.inf, -np.inf], ['positive_infinity', 'negative_infinity']).fillna('nonfinite')
    digest = stable_hash({'rows': evidence.to_dict('records')}) if not rows.empty else stable_hash([])
    return AuditReport(not issues, tuple(issues), ('原始无保护规则仅作诊断，不混入主表。',), summary, digest)


def day_code_paths(settings):
    root = settings.project_root
    paths = list((root / 'src/vehicle_task_rl').glob('**/day_*.py'))
    paths += [root / p for p in ('src/vehicle_task_rl/env/scheduling.py',
                                'src/vehicle_task_rl/graph/state_graph.py', 'src/vehicle_task_rl/algorithms/ppo.py',
                                'src/vehicle_task_rl/training/teachers.py', 'src/vehicle_task_rl/training/imitation.py',
                                'src/vehicle_task_rl/routing/road_network.py', 'src/vehicle_task_rl/synthetic/generation.py')]
    paths += [p for p in (root / 'scripts').glob('*day*.py')]
    return {p.relative_to(root).as_posix(): p for p in sorted(set(paths))}


def day_dataset_seal(root, manifest):
    files = {'manifest.json': Path(root) / 'manifest.json'}
    for name, digest in manifest['files'].items():
        path = checked_path(root, name)
        if not path.is_file() or hash_inputs({'x': path})['x'] != digest:
            raise ValueError(f'dataset file hash mismatch: {name}')
        files[name] = path
    return stable_hash(hash_inputs(files))


def _instance_inventory(root, manifest):
    expected = {r['instance_path'] for r in manifest['records']}
    if len(expected) != len(manifest['records']):
        raise ValueError('duplicate sealed instance paths')
    actual = {p.relative_to(root).as_posix() for p in (Path(root) / 'instances').rglob('*.pkl')}
    if actual != expected:
        raise ValueError('instance inventory differs from approved records')


def load_day_instances(root, split):
    """Read only manifest-listed, hash-verified bytes; never a directory glob."""
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    _instance_inventory(root, manifest)
    values = []
    for record in sorted(manifest['records'], key=lambda r: r['instance_path']):
        if record['split'] != split:
            continue
        path = checked_path(root, record['instance_path'])
        raw = path.read_bytes()
        import hashlib
        if hashlib.sha256(raw).hexdigest() != manifest['files'].get(record['instance_path']):
            raise ValueError('day instance bytes differ from sealed record')
        value = pickle.loads(raw)
        if (value.instance_id != record['instance_id'] or value.split.value != split or
                value.n_tasks != record['task_count'] or len(value.vehicles) != record['vehicle_count']):
            raise ValueError('day instance identity or dimensions differ from sealed record')
        values.append(value)
    if not values:
        raise FileNotFoundError(f'no sealed {split} day instances')
    return values


def verify_sampling_provenance(root, settings):
    """Rebind copies and the exact deterministic split to trusted source inputs."""
    from .day_generation import _context
    from .day_split import build_template_pools
    root = Path(root)
    templates, vehicles, table = _context(settings)
    for name in ('templates.jsonl', 'retained_orders.csv', 'audit_before.json', 'source_hashes.json'):
        if (root / name).read_bytes() != (settings.template_root / name).read_bytes():
            raise ValueError(f'copied template source differs: {name}')
    loaded = {t.template_id: table.time((t.origin_lon, t.origin_lat),
                                      (t.destination_lon, t.destination_lat)) for t in templates}
    expected = build_template_pools(templates, loaded, settings.seed)
    splits = json.loads((root / 'template_splits.json').read_text(encoding='utf-8'))
    if not expected.summary['passed'] or splits != {s: [t.template_id for t in pool]
                                                   for s, pool in expected.pools.items()}:
        raise ValueError('template split differs from approved deterministic coverage/specification gates')
    pre = json.loads((root / 'precheck.json').read_text(encoding='utf-8'))
    if (pre.get('passed') is not True or pre.get('source_hashes') != hash_inputs(settings.input_paths()) or
            pre.get('split_summary') != expected.summary or pre.get('category_weights') != expected.category_weights):
        raise ValueError('precheck sampling provenance differs from independent recomputation')
    return templates, vehicles, table, expected.pools


def _manifest_checks(root, manifest, settings):
    if manifest.get('version') != 2 or manifest.get('normalization_fit_split') != 'train':
        raise ValueError('incorrect day version or normalization provenance')
    if manifest.get('source_hashes') != hash_inputs(settings.input_paths()):
        raise ValueError('original/template/day sources changed')
    if manifest.get('code_hashes') != hash_inputs(day_code_paths(settings)):
        raise ValueError('generation/guard/audit code changed')
    if not manifest.get('precheck_passed') or not manifest.get('calibration_passed'):
        raise ValueError('precheck/calibration not approved')
    mandatory = {'templates.jsonl', 'retained_orders.csv', 'audit_before.json', 'source_hashes.json',
                 'template_splits.json', 'precheck.json', 'calibration.json', 'pilot_baselines.csv',
                 'normalization.json', 'service_distributions.json', 'formal_candidates.json'}
    if not mandatory <= set(manifest['files']):
        raise ValueError('mandatory consumed artifact missing from sealed file list')
    records = manifest['records']
    if len({r['instance_id'] for r in records}) != len(records):
        raise ValueError('duplicate instance ids')
    expected = {(s, n): c for s in ('train', 'validation', 'test')
                for n, c in zip(settings.task_counts, settings.train_counts if s == 'train'
                                else [settings.holdout_per_scale] * len(settings.task_counts))}
    actual = Counter((r['split'], r['task_count']) for r in records)
    if actual != expected:
        raise ValueError('incomplete split/scale counts')
    seal = day_dataset_seal(root, manifest)
    _instance_inventory(Path(root), manifest)
    for record in records:
        for field in ('instance_path', 'cache_path', 'metadata_path'):
            path = checked_path(root, record[field])
            if record[field] not in manifest['files'] or not path.is_file():
                raise ValueError('record missing from sealed file list')
    return seal


def _day_profile(instance, metadata):
    """Outcome-independent load bounds and a labelled competition proxy."""
    compatible = [frozenset(i for i, v in enumerate(instance.vehicles)
                           if v.category == t.required_category and v.tonnage >= t.minimum_tonnage)
                  for t in instance.tasks]
    bounds = []
    for category in sorted({t.required_category for t in instance.tasks}):
        thresholds = sorted({t.minimum_tonnage for t in instance.tasks if t.required_category == category})
        for tonnage in thresholds:
            tasks = [t for t in instance.tasks if t.required_category == category and t.minimum_tonnage >= tonnage]
            vehicles = sum(v.category == category and v.tonnage >= tonnage for v in instance.vehicles)
            if not vehicles:
                raise ValueError('profile has no compatible vehicle')
            bounds.append({'category': category, 'minimum_tonnage': tonnage,
                           'order_count': len(tasks), 'compatible_vehicle_count': vehicles,
                           'processing_load_lower_bound_min': sum(t.processing_min for t in tasks) / vehicles})
    competing = 0
    for i, a in enumerate(instance.tasks):
        for j in range(i + 1, instance.n_tasks):
            b = instance.tasks[j]
            if (abs(metadata['slot_bins'][i] - metadata['slot_bins'][j]) <= 1 and
                    compatible[i] & compatible[j] and
                    (a.origin_lon, a.origin_lat, a.destination_lon, a.destination_lat) !=
                    (b.origin_lon, b.origin_lat, b.destination_lon, b.destination_lat)):
                competing += 1
    return {'instance_id': instance.instance_id, 'split': instance.split.value,
            'task_count': instance.n_tasks, 'vehicle_count': len(instance.vehicles),
            'specification_load_lower_bounds': bounds,
            'single_compatible_order_fraction': sum(len(v) == 1 for v in compatible) / instance.n_tasks,
            'adjacent_due_bin_shared_vehicle_different_route_pairs': competing,
            'competition_interpretation': '相邻交期、共享兼容车辆且路线不同的订单对；这是竞争代理，不是不可能准时的证明。'}


def _verify_service_distributions(root, manifest, retained_service):
    """Recompute both populations from sealed artifacts, not supplied counts."""
    for name in ('formal_candidates.json', 'service_distributions.json'):
        if name not in manifest['files']:
            raise ValueError('candidate evidence missing from sealed files')
    ledger = json.loads((root / 'formal_candidates.json').read_text(encoding='utf-8'))
    if len({r['instance_id'] for r in ledger}) != len(ledger):
        raise ValueError('duplicate formal candidate ids')
    records = {r['instance_id']: r for r in manifest['records']}
    categories = sorted(retained_service['load'])
    candidate = {stage: {c: Counter() for c in categories} for stage in ('load', 'unload')}
    accepted, reasons = set(), Counter()
    for row in ledger:
        name = row['candidate_path']
        path = checked_path(root, name)
        if name not in manifest['files']:
            raise ValueError('candidate not sealed')
        payload = path.read_bytes()
        day = pickle.loads(payload)
        if (day.instance_id != row['instance_id'] or day.n_tasks != row['task_count'] or
                day.split.value != row['split'] or row['passed'] is not (not row['reasons'])):
            raise ValueError('candidate ledger identity or acceptance mismatch')
        for task in day.tasks:
            for stage in ('load', 'unload'):
                value = getattr(task, f'{stage}_min')
                if not math.isfinite(value) or value != int(value):
                    raise ValueError('candidate service time not finite integer')
                candidate[stage].setdefault(task.required_category, Counter())[str(int(value))] += 1
        if row['passed']:
            accepted.add(day.instance_id)
            if day.instance_id not in records or payload != checked_path(root, records[day.instance_id]['instance_path']).read_bytes():
                raise ValueError('retained instance differs from accepted candidate')
        else:
            reasons.update(row['reasons'])
    if accepted != set(records):
        raise ValueError('accepted candidates do not match retained records')
    supplied = json.loads((root / 'service_distributions.json').read_text(encoding='utf-8'))
    if supplied.get('candidate') != candidate or supplied.get('retained') != retained_service:
        raise ValueError('candidate/retained service distribution mismatch')
    return {'formal_candidate_count': len(ledger), 'rejected_candidate_count': len(ledger) - len(accepted),
            'candidate_rejection_reasons': dict(reasons), 'candidate_retained_service_verified': True,
            'candidate_service_counts': {s: {c: dict(v) for c, v in counts.items()} for s, counts in candidate.items()},
            'retained_service_counts': {s: {c: dict(v) for c, v in counts.items()} for s, counts in retained_service.items()}}


def audit_day_dataset(root: Path, settings) -> AuditReport:
    root = Path(root)
    issues, summary = [], {}
    seal = ''
    try:
        manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
        seal = _manifest_checks(root, manifest, settings)
        approved_templates, _, _, _ = verify_sampling_provenance(root, settings)
        templates = {t.template_id: t for t in approved_templates}
        pools = json.loads((root / 'template_splits.json').read_text(encoding='utf-8'))
        if set.union(*(set(p) for p in pools.values())) != set(templates) or any(
                set(pools[a]) & set(pools[b]) for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test'))):
            raise ValueError('template pool coverage or isolation failed')
        road = RoadNetwork.from_legacy(settings.node_json, settings.paths_json)
        vehicles = {v.vehicle_id: v for v in load_vehicles(settings.vehicles_csv)}
        rng = np.random.default_rng(settings.seed)
        fixed, all_train, correlated_count, total_orders, ect_maxima = {}, [], 0, 0, []
        specifications, due_counts, profiles = {}, Counter(), []
        retained_service = {stage: {c: Counter() for c in ('叉车', '货车', '牵引车')}
                            for stage in ('load', 'unload')}

        def route(a, b):
            return road.distance_m(road.project('a', *a), road.project('b', *b)) / (settings.speed_kmh * 1000 / 60)

        for record in manifest['records']:
            instance = pickle.loads(checked_path(root, record['instance_path']).read_bytes())
            metadata = json.loads(checked_path(root, record['metadata_path']).read_text(encoding='utf-8'))
            cache = load_routing_cache(checked_path(root, record['cache_path']), expected_fingerprint=record['cache_fingerprint'])
            if instance.instance_id != record['instance_id'] or instance.split.value != record['split'] or instance.n_tasks != record['task_count']:
                raise ValueError('instance identity mismatch')
            if len({t.task_id for t in instance.tasks}) != instance.n_tasks:
                raise ValueError('duplicate task ids')
            ids = tuple(v.vehicle_id for v in instance.vehicles)
            if len(set(ids)) != len(ids) or any(vehicles.get(v.vehicle_id) != v for v in instance.vehicles):
                raise ValueError('vehicle altered or cloned')
            if ids != tuple(manifest['fleets'][str(instance.n_tasks)]):
                raise ValueError('fleet differs from fixed calibrated fleet')
            fixed.setdefault(instance.n_tasks, ids)
            if fixed[instance.n_tasks] != ids:
                raise ValueError('fleet changes per instance')
            errors = validate_instance(instance, settings)
            if errors:
                raise ValueError(f'instance physics: {errors}')
            cert = DayCertificate(tuple(tuple(int(j) for j in q) for q in metadata['certificate']['vehicle_orders']))
            errors = validate_day_instance(instance, cert, horizon_min=settings.day_horizon_min, ect_limit_min=settings.ect_limit_min)
            if errors:
                raise ValueError(f'certificate: {errors}')
            reference = ect_reference(instance)
            if not np.allclose(reference.completion_min, metadata['certificate']['completion_min'], atol=1e-8, rtol=0):
                raise ValueError('certificate completion mismatch')
            if len(metadata['template_ids']) != instance.n_tasks or len(metadata['slot_bins']) != instance.n_tasks or len(metadata['correlated_batch_ids']) != instance.n_tasks:
                raise ValueError('order metadata alignment')
            for j, (task, tid) in enumerate(zip(instance.tasks, metadata['template_ids'])):
                if tid not in pools[instance.split.value]:
                    raise ValueError('template leakage')
                t = templates[tid]
                if (task.task_type, task.required_category, task.minimum_tonnage, task.origin_lon, task.origin_lat,
                    task.destination_lon, task.destination_lat) != (t.task_type, t.required_category, t.minimum_tonnage,
                    t.origin_lon, t.origin_lat, t.destination_lon, t.destination_lat):
                    raise ValueError('joint template fields altered')
                if not math.isclose(task.loaded_travel_min, route((task.origin_lon, task.origin_lat),
                                                                 (task.destination_lon, task.destination_lat)), abs_tol=1e-8, rel_tol=0):
                    raise ValueError('loaded route mismatch')
                b = min(11, int((task.due_min - 60) // 55))
                if not 60 <= task.due_min <= 720 or b != metadata['slot_bins'][j]:
                    raise ValueError('due window or bin mismatch')
            bins = Counter(metadata['slot_bins'])
            counts = [bins[b] for b in range(12)]
            if max(counts) - min(counts) > 1:
                raise ValueError('due slots not uniform')
            batches = {}
            for j, batch in enumerate(metadata['correlated_batch_ids']):
                if batch is not None:
                    batches.setdefault(batch, []).append(j)
            for indices in batches.values():
                if not 3 <= len(indices) <= 6 or len({(templates[metadata['template_ids'][j]].business_subtype,
                    templates[metadata['template_ids'][j]].destination_id, instance.tasks[j].required_category) for j in indices}) != 1:
                    raise ValueError('batch joint grouping mismatch')
                if max(metadata['slot_bins'][j] for j in indices) - min(metadata['slot_bins'][j] for j in indices) > 1:
                    raise ValueError('batch window spans too far')
            np.testing.assert_allclose(cache.loaded_travel_min, [t.loaded_travel_min for t in instance.tasks], atol=1e-8, rtol=0)
            np.testing.assert_allclose(cache.initial_empty_min, instance.initial_empty_min, atol=1e-8, rtol=0)
            np.testing.assert_allclose(cache.successor_empty_min, instance.successor_empty_min, atol=1e-8, rtol=0)
            if cache.task_ids != tuple(t.task_id for t in instance.tasks) or cache.metadata['source_hashes'] != manifest['source_hashes']:
                raise ValueError('routing provenance mismatch')
            edges = {(v, j, -1) for v, q in enumerate(cert.vehicle_orders) for j in q[:1]}
            edges |= {(v, j, q[i - 1]) for v, q in enumerate(cert.vehicle_orders) for i, j in enumerate(q) if i > 0}
            edges |= {(int(rng.integers(len(instance.vehicles))), int(rng.integers(instance.n_tasks)), -1) for _ in range(50)}
            edges |= {(0, int(rng.integers(instance.n_tasks)), int(rng.integers(instance.n_tasks))) for _ in range(50)}
            for v, j, previous in edges:
                if previous == j:
                    continue
                a = ((instance.vehicles[v].initial_lon, instance.vehicles[v].initial_lat) if previous < 0
                     else (instance.tasks[previous].destination_lon, instance.tasks[previous].destination_lat))
                b = (instance.tasks[j].origin_lon, instance.tasks[j].origin_lat)
                stored = instance.initial_empty_min[v][j] if previous < 0 else instance.successor_empty_min[previous][j]
                if not math.isclose(stored, route(a, b), abs_tol=1e-8, rel_tol=0):
                    raise ValueError('empty route mismatch')
            total_orders += instance.n_tasks
            correlated_count += sum(b is not None for b in metadata['correlated_batch_ids'])
            ect_maxima.append(reference.makespan)
            due_counts.update(metadata['slot_bins'])
            profiles.append(_day_profile(instance, metadata))
            for task in instance.tasks:
                specifications.setdefault(task.required_category, Counter())[str(float(task.minimum_tonnage))] += 1
                for stage in ('load', 'unload'):
                    retained_service[stage][task.required_category][str(int(getattr(task, f'{stage}_min')))] += 1
            if instance.split.value == 'train':
                all_train.append(instance)
        from .day_generation import fit_day_normalization
        if json.loads((root / 'normalization.json').read_text(encoding='utf-8')) != fit_day_normalization(all_train, tuple(templates.values())):
            raise ValueError('normalization not fitted only on training pool')
        fraction = correlated_count / total_orders
        if not .4 <= fraction <= .6:
            raise ValueError('actual correlated fraction outside 40–60%')
        pilot = pd.read_csv(root / 'pilot_baselines.csv')
        difficulty = day_difficulty_gate(pilot)
        if not difficulty.passed:
            raise ValueError(f'difficulty gate failed: {difficulty.issues}')
        service_summary = _verify_service_distributions(root, manifest, retained_service)
        summary = {'instances': len(manifest['records']), 'orders': total_orders,
                   'correlated_fraction': fraction, 'max_ect_makespan': max(ect_maxima),
                   'ect_makespan_quantiles': np.quantile(ect_maxima, [0, .5, .9, 1]).tolist(),
                   'fixed_fleets': {str(k): list(v) for k, v in fixed.items()}, 'difficulty': difficulty.summary,
                   'category_specification_counts': {c: dict(v) for c, v in specifications.items()},
                   'due_bin_counts': [due_counts[i] for i in range(12)],
                   'per_instance_load_and_competition': profiles, **service_summary}
    except (OSError, ValueError, KeyError, TypeError, IndexError, AssertionError) as exc:
        issues.append(str(exc))
    report = AuditReport(not issues, tuple(issues), ('合成留出不是部署证据；证书保护为保守约束。',), summary, seal)
    write_json(root / 'audit_after.json', asdict(report))
    (root / '合成后数据审核.md').write_text('# 日内小运力数据审核\n\n' +
        ('通过，允许进入烟测和训练。' if report.passed else '未通过，禁止训练。') + '\n\n' +
        json.dumps(asdict(report), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return report


def require_day_data_approval(root: Path, settings) -> dict[str, str]:
    root = Path(root)
    if not (root / 'audit_after.json').is_file() or settings is None:
        raise ValueError('day data approval missing')
    report = json.loads((root / 'audit_after.json').read_text(encoding='utf-8'))
    if report.get('passed') is not True:
        raise ValueError('day data approval failed')
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    seal = _manifest_checks(root, manifest, settings)
    if seal != report.get('fingerprint'):
        raise ValueError('day data approval seal changed')
    return {'dataset_seal': seal, 'day_settings': settings.settings_hash,
            'manifest_hash': hash_inputs({'x': root / 'manifest.json'})['x'],
            'code_fingerprint': stable_hash(manifest['code_hashes'])}
