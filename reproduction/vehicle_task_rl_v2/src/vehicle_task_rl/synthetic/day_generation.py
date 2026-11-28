"""Staged day-v2 synthesis. Failed gates never produce a trainable manifest."""
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import pickle
import shutil
from typing import Literal

import numpy as np
import pandas as pd

from vehicle_task_rl.baselines import ect_reference
from vehicle_task_rl.data.prepare import _normalization
from vehicle_task_rl.env.day_guard import make_ect_certificate
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.routing import road_network as routing
from vehicle_task_rl.routing.cache import DailyRoutingCache, save_routing_cache
from vehicle_task_rl.training.teachers import dispatch_schedule, pair_action_index
from .audit import write_json
from .budget import RunBudget
from .day_audit import day_code_paths, day_difficulty_gate, verify_sampling_provenance
from .day_capacity import calibrate_fleets
from .day_deadlines import assign_day_deadlines
from .day_sampling import make_base_day, sample_orders
from .day_split import build_template_pools
from .generation import RouteTable, load_approved_templates
from .schema import Template
from .settings import SyntheticSettings
from .sources import hash_inputs
from .templates import CATEGORIES, load_vehicles, stable_hash


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    write_json(temporary, value)
    temporary.replace(path)


def fit_day_normalization(train, templates):
    if not train or any(i.split.value != 'train' for i in train):
        raise ValueError('normalization requires train only')
    result = _normalization(train)
    result['vehicle_categories'] = list(CATEGORIES)
    result['task_types'] = sorted({t.task_type for t in templates})
    vehicles = [v for i in train for v in i.vehicles]
    for key, values in (('vehicle_tonnage', [v.tonnage for v in vehicles]),
                        ('longitude', [v.initial_lon for v in vehicles] +
                         [x for i in train for t in i.tasks for x in (t.origin_lon, t.destination_lon)]),
                        ('latitude', [v.initial_lat for v in vehicles] +
                         [x for i in train for t in i.tasks for x in (t.origin_lat, t.destination_lat)])):
        result['continuous_mean'][key] = float(np.mean(values))
        result['continuous_std'][key] = max(float(np.std(values)), 1e-8)
    return result


def generate_candidate(pool, weights, fleet, table, settings, *, instance_id, split,
                       task_count, sampling_seed):
    sample = sample_orders(pool, weights, task_count, sampling_seed,
                           batch_fraction=settings.batch_fraction, batch_size_range=settings.batch_size_range)
    day = make_base_day(sample, fleet, table, settings, instance_id=instance_id, split=split)
    metadata = {'template_ids': [t.template_id for t in sample.templates],
                'sampled_batch_ids': sample.batch_ids, 'sampling_seed': sampling_seed}
    try:
        if not all(any(v.category == t.required_category and v.tonnage >= t.minimum_tonnage for v in fleet) for t in day.tasks):
            return day, metadata, ('no_compatible_vehicle',)
        reference = ect_reference(day)
        metadata['raw_ect_makespan'] = reference.makespan
        if reference.makespan > settings.ect_limit_min:
            return day, metadata, ('ect_capacity',)
        assigned = assign_day_deadlines(day, sample, seed=settings.seed)
        day = assigned.instance
        cert = make_ect_certificate(day)
        metadata.update(slot_bins=assigned.slot_bins, correlated_batch_ids=assigned.correlated_batch_ids,
                        fallback_reasons=assigned.fallback_reasons,
                        certificate={'vehicle_orders': cert.vehicle_orders,
                                     'assignments': reference.assignments, 'completion_min': reference.completion_min})
        return day, metadata, ()
    except ValueError as exc:
        return day, metadata, (f'structure:{exc}',)


def _context(settings):
    # The v1 settings/hash map must be verified in its own vocabulary.
    # Day settings are an additional source, never substituted for v1 settings.
    old_settings = SyntheticSettings.load(settings.template_config)
    templates, _ = load_approved_templates(settings.template_root, old_settings)
    vehicles = load_vehicles(settings.vehicles_csv)
    road = routing.RoadNetwork.from_legacy(settings.node_json, settings.paths_json)
    table = RouteTable(road, [(t.origin_lon, t.origin_lat) for t in templates] +
                       [(t.destination_lon, t.destination_lat) for t in templates] +
                       [(v.initial_lon, v.initial_lat) for v in vehicles], settings.speed_kmh)
    return templates, vehicles, table


def _load_precheck(root, settings):
    path = root / 'precheck.json'
    if not path.is_file():
        raise ValueError('precheck approval missing before calibration/generation')
    state = json.loads(path.read_text(encoding='utf-8'))
    if state.get('passed') is not True or state.get('source_hashes') != hash_inputs(settings.input_paths()):
        raise ValueError('precheck failed or sources changed')
    templates, vehicles, table, pools = verify_sampling_provenance(root, settings)
    return state, templates, vehicles, table, pools


def _candidate_file(root, stage, day, metadata, reasons):
    folder = root / 'candidates' / stage
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{day.instance_id}.pkl'
    if path.exists():
        raise FileExistsError('candidate evidence already exists')
    path.write_bytes(pickle.dumps(day, protocol=5))
    row = {'instance_id': day.instance_id, 'split': day.split.value, 'task_count': day.n_tasks,
           'passed': not reasons, 'reasons': reasons, 'candidate_path': path.relative_to(root).as_posix(),
           'template_ids': metadata['template_ids'], 'sampling_seed': metadata['sampling_seed']}
    _atomic_json(path.with_suffix('.json'), {**row, 'metadata': metadata})
    return row


def _pilot_metrics(instance, rule, mode, budget):
    if budget.expired():
        raise TimeoutError('pilot cumulative budget exhausted')
    env = VehicleTaskEnv(0, day_horizon_min=720 if mode == 'guarded' else None)
    env.reset(instance)
    pairs = []
    while env.remaining_mask.any():
        if budget.expired():
            raise TimeoutError('pilot cumulative budget exhausted within dispatch')
        actions = env.feasible_actions()
        best = {}
        for i, (v, j) in enumerate(actions):
            v, j = int(v), int(j)
            finish = env.vehicle_available[v] + env._deadhead(v, j) + instance.tasks[j].processing_min
            key = (float(finish), instance.vehicles[v].vehicle_id)
            if j not in best or key < best[j][0]:
                best[j] = key, i
        options = []
        for j, ((finish, vehicle_id), i) in best.items():
            task = instance.tasks[j]
            primary = finish if rule == 'ect' else task.due_min if rule == 'edd' else task.due_min - finish
            key = (primary, vehicle_id, task.task_id) if rule == 'ect' else (primary, finish, task.task_id, vehicle_id)
            options.append((key, i))
        action = min(options)[1]
        pairs.append(tuple(map(int, actions[action])))
        env.step(action)
    from vehicle_task_rl.env.metrics import compute_metrics
    metrics = compute_metrics(env)
    return {'instance_id': instance.instance_id, 'task_count': instance.n_tasks, 'policy': rule, 'mode': mode,
            'total_tardiness': metrics.total_tardiness, 'makespan': float(env.completion_min.max()),
            'all_tasks_completed': len(pairs) == instance.n_tasks,
            'day_feasible': bool((env.completion_min <= 720).all()),
            'blocked_action_fraction': env.blocked_candidate_count / max(1, env.compatible_candidate_count),
            'guard_seconds': env.guard_seconds}


def _archive_failed_precheck(root, settings):
    path = root / 'precheck.json'
    if not path.is_file():
        raise ValueError('retry requires a failed precheck')
    previous = json.loads(path.read_text(encoding='utf-8'))
    if (previous.get('passed') is not False or
            any((root / p).exists() for p in ('calibration.json', 'pilot_budget.json', 'manifest.json', 'candidates', 'instances'))):
        raise ValueError('retry is forbidden after approval or calibration/generation')
    if previous.get('source_hashes') != hash_inputs(settings.input_paths()):
        raise ValueError('retry inputs changed; preserve failed precheck')
    if any(p.is_dir() and p.name != 'precheck_history' for p in root.iterdir()):
        raise ValueError('retry found unknown stage artifacts')
    history = root / 'precheck_history'
    index = 1
    while (history / f'attempt-{index:03d}').exists():
        index += 1
    archive = history / f'attempt-{index:03d}'
    archive.mkdir(parents=True, exist_ok=False)
    files = [p for p in root.iterdir() if p.is_file()]
    for source in files:
        shutil.copyfile(source, archive / source.name)
    originals = hash_inputs({p.name: p for p in files})
    if originals != hash_inputs({p.name: archive / p.name for p in files}):
        raise OSError('retry archive hash verification failed')
    _atomic_json(archive / 'archive_hashes.json', originals)


def _precheck(settings, *, retry_precheck=False):
    root = settings.output_root
    if (root / 'precheck.json').exists() and not retry_precheck:
        raise FileExistsError('precheck already recorded; preserve it')
    if retry_precheck:
        _archive_failed_precheck(root, settings)
    templates, vehicles, table = _context(settings)
    sources = hash_inputs(settings.input_paths())
    loaded = {t.template_id: table.time((t.origin_lon, t.origin_lat), (t.destination_lon, t.destination_lat)) for t in templates}
    split = build_template_pools(templates, loaded, settings.seed)
    state = {'passed': split.summary['passed'], 'source_hashes': sources,
             'category_weights': split.category_weights, 'split_summary': split.summary,
             'template_count': len(templates), 'vehicle_count': len(vehicles)}
    for name in ('templates.jsonl', 'retained_orders.csv', 'audit_before.json', 'source_hashes.json'):
        target = root / name
        if target.exists():
            if not retry_precheck or target.read_bytes() != (settings.template_root / name).read_bytes():
                raise FileExistsError(f'precheck copy would overwrite {name}')
        else:
            shutil.copyfile(settings.template_root / name, target)
    _atomic_json(root / 'template_splits.json', {s: [t.template_id for t in p] for s, p in split.pools.items()})
    _atomic_json(root / 'precheck.json', state)
    (root / '合成前数据审核.md').write_text('# 日内小运力合成前审核\n\n' +
        ('通过。' if state['passed'] else '未通过，禁止继续生成或训练。') + '\n\n' +
        json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    if not state['passed']:
        raise ValueError('precheck distribution/holdout gate failed; see report')
    return root / 'precheck.json'


def _calibrate(settings):
    root = settings.output_root
    if (root / 'calibration.json').exists():
        raise FileExistsError('calibration already recorded; do not reset pilot budget')
    pre, templates, vehicles, table, pools = _load_precheck(root, settings)
    budget = RunBudget(root / 'pilot_budget.json', settings.pilot_limit_seconds)
    if budget.expired():
        raise TimeoutError('pilot budget exhausted')
    budget.begin_session()
    ledger, rows = [], []
    state = {'passed': False, 'source_hashes': pre['source_hashes']}
    try:
        pilots = {}
        for n in settings.task_counts:
            values = []
            for index in range(20):
                if budget.expired():
                    raise TimeoutError('pilot budget exhausted in capacity sampling')
                iid = f'capacity-{n}-{index:02d}'
                seed = int(stable_hash((settings.seed, 'capacity', n, index))[:16], 16)
                sampled = sample_orders(pools['train'], pre['category_weights'], n, seed,
                                        batch_fraction=settings.batch_fraction, batch_size_range=settings.batch_size_range)
                day = make_base_day(sampled, vehicles, table, settings, instance_id=iid, split='train')
                _candidate_file(root, 'capacity', day, {'template_ids': [t.template_id for t in sampled.templates],
                                'sampled_batch_ids': sampled.batch_ids, 'sampling_seed': seed}, ())
                values.append(day)
            pilots[n] = tuple(values)
        fleets = calibrate_fleets(pilots, vehicles, settings, budget)
        state['fleets'] = {str(n): [v.vehicle_id for v in f] for n, f in fleets.items()}
        for n in settings.task_counts:
            accepted = 0
            for attempt in range(60):
                if budget.expired():
                    raise TimeoutError('pilot budget exhausted in difficulty sampling')
                iid = f'difficulty-{n}-{attempt:03d}'
                seed = int(stable_hash((settings.seed, 'difficulty', n, attempt))[:16], 16)
                day, meta, reasons = generate_candidate(pools['train'], pre['category_weights'], fleets[n], table,
                    settings, instance_id=iid, split='train', task_count=n, sampling_seed=seed)
                ledger.append(_candidate_file(root, 'difficulty', day, meta, reasons))
                _atomic_json(root / 'pilot_candidates.json', ledger)
                if reasons:
                    continue
                for mode in ('guarded', 'raw_diagnostic'):
                    for rule in ('ect', 'edd', 'min_slack'):
                        rows.append(_pilot_metrics(day, rule, mode, budget))
                        pd.DataFrame(rows).to_csv(root / 'pilot_baselines.csv', index=False, encoding='utf-8-sig')
                accepted += 1
                print(f'difficulty {n}: {accepted}/20, elapsed={budget.elapsed_seconds():.1f}s', flush=True)
                if accepted == 20:
                    break
            if accepted != 20:
                raise ValueError(f'difficulty candidate attempts exhausted at scale {n}')
        gate = day_difficulty_gate(pd.DataFrame(rows))
        _atomic_json(root / 'difficulty_gate.json', asdict(gate))
        related = sum(sum(b is not None for b in json.loads(
            (root / r['candidate_path']).with_suffix('.json').read_text(encoding='utf-8'))['metadata']['correlated_batch_ids'])
                      for r in ledger if r['passed'])
        total = sum(r['task_count'] for r in ledger if r['passed'])
        state['correlated_fraction'] = related / total
        state['difficulty'] = asdict(gate)
        if not gate.passed or not .4 <= related / total <= .6:
            raise ValueError('calibration difficulty/batch gate failed')
        if budget.expired():
            raise TimeoutError('pilot budget exhausted at final gate')
        if pre['source_hashes'] != hash_inputs(settings.input_paths()):
            raise ValueError('sources changed during calibration')
        state['passed'] = True
    except (ValueError, TimeoutError) as exc:
        state['error'] = str(exc)
        raise
    finally:
        budget.close_session()
        state['elapsed_seconds'] = budget.elapsed_seconds()
        _atomic_json(root / 'calibration.json', state)
        (root / '训练先导审核.md').write_text('# 小运力容量与难度先导\n\n' +
            json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return root / 'calibration.json'


def _generate(settings):
    root = settings.output_root
    if not (root / 'calibration.json').is_file():
        raise ValueError('calibration approval missing')
    calibration = json.loads((root / 'calibration.json').read_text(encoding='utf-8'))
    if calibration.get('passed') is not True:
        raise ValueError('calibration gate not approved')
    pre, templates, vehicles, table, pools = _load_precheck(root, settings)
    if calibration['source_hashes'] != pre['source_hashes']:
        raise ValueError('calibration inputs changed')
    by_id = {v.vehicle_id: v for v in vehicles}
    fleets = {int(n): tuple(by_id[x] for x in ids) for n, ids in calibration['fleets'].items()}
    records, ledger, train, candidate_service, retained_service = [], [], [], {}, {}
    for name in ('load', 'unload'):
        candidate_service[name] = {c: Counter() for c in CATEGORIES}
        retained_service[name] = {c: Counter() for c in CATEGORIES}
    for split in ('train', 'validation', 'test'):
        targets = settings.train_counts if split == 'train' else [settings.holdout_per_scale] * len(settings.task_counts)
        for n, target in zip(settings.task_counts, targets):
            accepted = 0
            for attempt in range(3 * target):
                iid = f'{split}-{n}-{attempt:03d}'
                seed = int(stable_hash((settings.seed, 'formal', split, n, attempt))[:16], 16)
                day, meta, reasons = generate_candidate(pools[split], pre['category_weights'], fleets[n], table,
                    settings, instance_id=iid, split=split, task_count=n, sampling_seed=seed)
                ledger.append(_candidate_file(root, 'formal', day, meta, reasons))
                for t in day.tasks:
                    candidate_service['load'][t.required_category][str(int(t.load_min))] += 1
                    candidate_service['unload'][t.required_category][str(int(t.unload_min))] += 1
                    if not reasons:
                        retained_service['load'][t.required_category][str(int(t.load_min))] += 1
                        retained_service['unload'][t.required_category][str(int(t.unload_min))] += 1
                _atomic_json(root / 'formal_candidates.json', ledger)
                if reasons:
                    continue
                folder = root / 'instances' / split
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f'{iid}.pkl'
                if path.exists():
                    raise FileExistsError('formal instance already exists')
                path.write_bytes(pickle.dumps(day, protocol=5))
                mp = path.with_suffix('.metadata.json')
                _atomic_json(mp, meta)
                sources = pre['source_hashes']
                cache_meta = {'source_hashes': sources, 'node_json_hash': sources['nodes'], 'paths_json_hash': sources['roads'],
                    'config_hash': sources['day_settings'], 'projection_threshold_m': settings.projection_threshold_m,
                    'gps_exclusion_hash': sources['template_audit'], 'coordinate_cleaning_version': 'reviewed_address_exact_v1',
                    'router_version': routing.ROUTER_VERSION, 'router_code_hash': hash_inputs({'x': Path(routing.__file__)})['x'],
                    'task_ids': [t.task_id for t in day.tasks], 'speed_kmh': settings.speed_kmh, 'day_version': 2,
                    'template_ids': meta['template_ids']}
                cache = DailyRoutingCache(tuple(t.task_id for t in day.tasks), np.asarray([t.loaded_travel_min for t in day.tasks]),
                                          np.asarray(day.initial_empty_min), np.asarray(day.successor_empty_min), cache_meta)
                cp = root / 'routing' / f'{iid}.routing.npz'
                save_routing_cache(cp, cache)
                records.append({'instance_id': iid, 'split': split, 'task_count': n, 'vehicle_count': len(fleets[n]),
                    'instance_path': path.relative_to(root).as_posix(), 'cache_path': cp.relative_to(root).as_posix(),
                    'metadata_path': mp.relative_to(root).as_posix(), 'cache_fingerprint': cache.fingerprint})
                if split == 'train':
                    train.append(day)
                accepted += 1
                if accepted == target:
                    break
            if accepted != target:
                raise ValueError(f'formal candidate attempts exhausted: {split}/{n}; evidence preserved')
            print(f'generated {split}/{n}: {accepted}', flush=True)
    _atomic_json(root / 'normalization.json', fit_day_normalization(train, templates))
    _atomic_json(root / 'service_distributions.json', {'candidate': candidate_service, 'retained': retained_service,
        'interpretation': '保留样本受结构/容量筛选，不宣称无条件独立均匀分布。'})
    _atomic_json(root / 'generation_status.json', {'passed': True, 'records': len(records), 'orders': sum(r['task_count'] for r in records)})
    files = {p.relative_to(root).as_posix(): p for p in root.rglob('*') if p.is_file() and p.suffix != '.tmp'
             and p.name not in ('manifest.json', 'audit_after.json', '合成后数据审核.md', 'phase_error.json')}
    sources = hash_inputs(settings.input_paths())
    if sources != pre['source_hashes']:
        raise ValueError('sources changed during generation')
    manifest = {'version': 2, 'seed': settings.seed, 'source_hashes': sources,
                'code_hashes': hash_inputs(day_code_paths(settings)), 'precheck_passed': True, 'calibration_passed': True,
                'normalization_fit_split': 'train', 'fleets': calibration['fleets'], 'records': records,
                'files': hash_inputs(files), 'batch_hypothesis': '50pct-synthetic-business-groups-3to6',
                'due_contract': {'start': 60, 'end': 720, 'bin_count': 12, 'tick': 5}}
    _atomic_json(root / 'manifest.json', manifest)
    return root / 'manifest.json'


def prepare_day_data(settings, *, phase: Literal['precheck', 'calibrate', 'generate'],
                     retry_precheck: bool = False) -> Path:
    root = Path(settings.output_root)
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'manifest.json').exists():
        raise FileExistsError('day dataset is already frozen')
    if phase not in ('precheck', 'calibrate', 'generate'):
        raise ValueError('unknown day-data phase')
    if retry_precheck and phase != 'precheck':
        raise ValueError('retry_precheck is only valid for precheck phase')
    try:
        if phase == 'precheck':
            return _precheck(settings, retry_precheck=retry_precheck)
        return {'precheck': _precheck, 'calibrate': _calibrate, 'generate': _generate}[phase](settings)
    except (ValueError, TimeoutError, OSError) as exc:
        # New numbered error artifacts preserve earlier failures as evidence.
        index = 1
        while (root / f'{phase}_error_{index:03d}.json').exists():
            index += 1
        _atomic_json(root / f'{phase}_error_{index:03d}.json', {'phase': phase, 'error_type': type(exc).__name__, 'error': str(exc)})
        raise
