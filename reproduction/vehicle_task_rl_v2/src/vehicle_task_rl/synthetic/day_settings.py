"""Independent, fail-closed contract for the approved day-v2 experiment."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import yaml


@dataclass(frozen=True)
class DayDataSettings:
    project_root: Path
    output_root: Path
    template_root: Path
    template_config: Path
    source_paths: tuple[Path, ...]
    node_json: Path
    paths_json: Path
    parking_json: Path
    vehicles_csv: Path
    seed: int
    speed_kmh: float
    projection_threshold_m: float
    bbox_margin_m: float
    handling_ranges: dict[str, tuple[int, int]]
    task_counts: tuple[int, ...]
    fleet_sizes: tuple[int, ...]
    train_counts: tuple[int, ...]
    holdout_per_scale: int
    day_horizon_min: int
    ect_limit_min: int
    pilot_limit_seconds: int
    due_start_min: int
    due_end_min: int
    bin_count: int
    batch_fraction: float
    batch_size_range: tuple[int, int]
    config_path: Path

    @classmethod
    def load(cls, path: Path) -> 'DayDataSettings':
        path = Path(path).resolve()
        c = yaml.safe_load(path.read_text(encoding='utf-8'))
        root = Path(c['project_root']).resolve()
        out = (root / c['output']).resolve()
        expected = root / 'data/synthetic/real_templates_day_v2'
        if out != expected or not out.is_relative_to(root):
            raise ValueError('output must be the independent day-v2 directory inside project')
        exact = {'task_counts': [60, 80, 100], 'fleet_sizes': [16, 20, 24, 28, 32],
                 'train_counts': [100, 100, 100], 'holdout_per_scale': 15,
                 'day_horizon_min': 720, 'ect_limit_min': 540, 'pilot_limit_seconds': 1800,
                 'due_start_min': 60, 'due_end_min': 720, 'bin_count': 12,
                 'batch_fraction': .5, 'batch_size_range': [3, 6], 'speed_kmh': 8,
                 'projection_threshold_m': 500, 'bbox_margin_m': 2000,
                 'handling_ranges': {'叉车': [10, 25], '货车': [15, 35], '牵引车': [20, 45]}}
        for key, value in exact.items():
            if c.get(key) != value:
                raise ValueError(f'day-v2 contract mismatch: {key}')
        if type(c['seed']) is not int or len(c['sources']) != 3:
            raise ValueError('invalid seed or source count')
        result = cls(root, out, (root / c['template_root']).resolve(),
                     (root / c['template_config']).resolve(),
                     tuple(Path(p).resolve() for p in c['sources']),
                     Path(c['node_json']).resolve(), Path(c['paths_json']).resolve(),
                     Path(c['parking_json']).resolve(), (root / c['vehicles_csv']).resolve(),
                     c['seed'], float(c['speed_kmh']), float(c['projection_threshold_m']),
                     float(c['bbox_margin_m']), {k: tuple(v) for k, v in c['handling_ranges'].items()},
                     tuple(c['task_counts']), tuple(c['fleet_sizes']), tuple(c['train_counts']),
                     c['holdout_per_scale'], c['day_horizon_min'], c['ect_limit_min'],
                     c['pilot_limit_seconds'], c['due_start_min'], c['due_end_min'],
                     c['bin_count'], c['batch_fraction'], tuple(c['batch_size_range']), path)
        if result.template_root == out or not result.template_root.is_relative_to(root):
            raise ValueError('invalid template input root')
        for label, input_path in result.input_paths().items():
            if not input_path.is_file():
                raise FileNotFoundError(f'missing input {label}: {input_path}')
        return result

    @property
    def settings_hash(self) -> str:
        return sha256(self.config_path.read_bytes()).hexdigest()

    def input_paths(self) -> dict[str, Path]:
        return {**{f'dispatch_{i}': p for i, p in enumerate(self.source_paths)},
                'nodes': self.node_json, 'roads': self.paths_json, 'parking': self.parking_json,
                'vehicles': self.vehicles_csv, 'day_settings': self.config_path,
                'template_settings': self.template_config,
                'templates': self.template_root / 'templates.jsonl',
                'template_audit': self.template_root / 'audit_before.json',
                'template_sources': self.template_root / 'source_hashes.json',
                'template_manifest': self.template_root / 'manifest.json'}
