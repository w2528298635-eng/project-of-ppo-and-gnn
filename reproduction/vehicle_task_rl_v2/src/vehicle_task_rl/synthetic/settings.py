from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass(frozen=True)
class SyntheticSettings:
    project_root: Path
    output_root: Path
    source_paths: tuple[Path,...]
    node_json: Path
    paths_json: Path
    parking_json: Path
    vehicles_csv: Path
    seed: int
    speed_kmh: float
    projection_threshold_m: float
    bbox_margin_m: float
    handling_ranges: dict[str,tuple[int,int]]
    task_counts: tuple[int,...]
    fleet_sizes: tuple[int,...]
    due_pressures: tuple[float,...]
    train_counts: tuple[int,...]
    holdout_per_scale: int
    minimum_templates_per_type: int
    config_path: Path

    @classmethod
    def load(cls,path:Path):
        path=Path(path).resolve(); c=yaml.safe_load(path.read_text(encoding='utf-8'))
        root=Path(c['project_root']).resolve(); out=(root/c['output']).resolve()
        if not out.is_relative_to(root):raise ValueError('output must stay inside project root')
        ranges={k:tuple(v) for k,v in c['handling_ranges'].items()}
        if set(ranges)!={'叉车','货车','牵引车'} or any(len(v)!=2 or any(type(x)!=int for x in v) or not 10<=v[0]<=v[1]<=45 for v in ranges.values()):raise ValueError('invalid handling ranges')
        if c['speed_kmh']<=0 or c['projection_threshold_m']<=0:raise ValueError('invalid route settings')
        if len(c['task_counts'])!=len(c['train_counts']) or any(x<=0 for x in c['task_counts']+c['train_counts']+c['fleet_sizes']):raise ValueError('invalid counts')
        return cls(root,out,tuple(Path(x) for x in c['sources']),Path(c['node_json']),Path(c['paths_json']),Path(c['parking_json']),root/c['vehicles_csv'],int(c['seed']),float(c['speed_kmh']),float(c['projection_threshold_m']),float(c['bbox_margin_m']),ranges,tuple(c['task_counts']),tuple(c['fleet_sizes']),tuple(c['due_pressures']),tuple(c['train_counts']),int(c['holdout_per_scale']),int(c['minimum_templates_per_type']),path)

    def input_paths(self):
        return {**{f'dispatch_{i}':p for i,p in enumerate(self.source_paths)},'nodes':self.node_json,'roads':self.paths_json,'parking':self.parking_json,'vehicles':self.vehicles_csv,'settings':self.config_path}
