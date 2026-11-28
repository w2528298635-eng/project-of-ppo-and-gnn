"""Independent small days; never slice formal orders or change their due dates."""
from dataclasses import replace
import json
import re

from vehicle_task_rl.synthetic.day_generation import _load_precheck, generate_candidate
from vehicle_task_rl.synthetic.templates import stable_hash


def smoke_config(cfg, tag):
    if not re.fullmatch('[a-z0-9][a-z0-9_-]{0,39}', tag):
        raise ValueError('invalid smoke tag')
    suffix = '_smoke_' + tag
    return replace(cfg, results_dir=cfg.results_dir.with_name(cfg.results_dir.name + suffix),
                   checkpoints_dir=cfg.checkpoints_dir.with_name(cfg.checkpoints_dir.name + suffix),
                   runtime=replace(cfg.runtime, max_stage_wall_hours=.25), evaluation={'every_updates': 1},
                   improvement={**cfg.improvement, 'pretrain_epochs': 2, 'total_updates': 2, 'episodes_per_update': 2})


def build_smoke_instances(cfg, settings, split):
    if split not in {'train', 'validation', 'test'}:
        raise ValueError('invalid smoke split')
    root = cfg.processed_dir
    pre, _, vehicles, table, pools = _load_precheck(root, settings)
    calibration = json.loads((root / 'calibration.json').read_text(encoding='utf-8'))
    if calibration.get('passed') is not True or calibration['source_hashes'] != pre['source_hashes']:
        raise ValueError('smoke source calibration not approved')
    ids = calibration['fleets'][str(min(settings.task_counts))]
    by_id = {v.vehicle_id: v for v in vehicles}
    fleet = tuple(by_id[x] for x in ids)
    sizes = (8, 12, 16, 20) if split == 'train' else (12, 20)
    instances = []
    for i, n in enumerate(sizes):
        for attempt in range(3):
            seed = int(stable_hash((cfg.seed, 'day-v2-smoke', split, i, attempt))[:16], 16)
            day, _, reasons = generate_candidate(pools[split], pre['category_weights'], fleet, table, settings,
                instance_id=f'smoke-{split}-{i:03d}', split=split, task_count=n, sampling_seed=seed)
            if not reasons:
                instances.append(day)
                break
        else:
            raise ValueError('bounded independent smoke generation failed')
    return instances
