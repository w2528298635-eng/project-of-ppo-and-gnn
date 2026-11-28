"""Tiny audited-input fixtures; not a source of experimental performance claims."""
from dataclasses import asdict, replace
import json
from pathlib import Path

import pandas as pd
import yaml

from vehicle_task_rl.synthetic.audit import bundle_fingerprint, write_json
from vehicle_task_rl.synthetic.day_settings import DayDataSettings
from vehicle_task_rl.synthetic.schema import Template, TemplateBundle
from vehicle_task_rl.synthetic.settings import SyntheticSettings
from vehicle_task_rl.synthetic.sources import hash_inputs


def tiny_settings(tmp_path):
    project = Path(__file__).resolve().parents[2]
    root = tmp_path
    nodes = root / 'nodes.json'
    roads = root / 'roads.json'
    write_json(nodes, [{'loc_name': 'A', 'center_location': {'lon': 121., 'lat': 31.}},
                       {'loc_name': 'B', 'center_location': {'lon': 121.005, 'lat': 31.}}])
    write_json(roads, {'edges': [{'from': '_TOP_/A', 'to': '_TOP_/B', 'distance_m': 477.}]})
    parking = root / 'parking.json'
    write_json(parking, {})
    sources = []
    for i in range(3):
        path = root / f'fixture{i}.xls'
        path.write_bytes(b'readonly-test-input')
        sources.append(path)
    vehicles = root / 'vehicles.csv'
    pd.DataFrame([{'vehicle_id': f'{c}-{i:02d}', 'category': c, 'tonnage': 10, 'parking_label': 'A',
                   'initial_lon': 121., 'initial_lat': 31.}
                  for c in ('叉车', '货车', '牵引车') for i in range(16)]).to_csv(vehicles, index=False)
    c = yaml.safe_load((project / 'configs/synthetic_data_v1.yaml').read_text(encoding='utf-8'))
    c.update(project_root=str(root), sources=list(map(str, sources)), node_json=str(nodes), paths_json=str(roads),
             parking_json=str(parking), vehicles_csv='vehicles.csv')
    old_config = root / 'old.yaml'
    old_config.write_text(yaml.safe_dump(c, allow_unicode=True), encoding='utf-8')
    old = SyntheticSettings.load(old_config)
    template_root = root / 'templates'
    template_root.mkdir()
    templates = tuple(Template(f'{cat}-{i}', 'transport', 'delivery', cat, f'A-{i}', 'B', 'assigned_spec_proxy', 1.,
                        121. + i * .0001, 31., 121.005, 31., 1)
                      for cat in ('叉车', '货车', '牵引车') for i in range(12))
    retained = pd.DataFrame([asdict(t) for t in templates])
    old_hashes = hash_inputs(old.input_paths())
    bundle = TemplateBundle(templates, retained, pd.DataFrame(), pd.DataFrame(), old_hashes)
    retained.to_csv(template_root / 'retained_orders.csv', index=False)
    (template_root / 'templates.jsonl').write_text(''.join(json.dumps(asdict(t), ensure_ascii=False) + '\n' for t in templates), encoding='utf-8')
    write_json(template_root / 'source_hashes.json', old_hashes)
    # Fixture represents the trusted pre-audited boundary; hash recomputation is real.
    write_json(template_root / 'audit_before.json', {'passed': True, 'fingerprint': bundle_fingerprint(bundle)})
    write_json(template_root / 'manifest.json', {'version': 1})
    contract = yaml.safe_load((project / 'configs/synthetic_day_v2.yaml').read_text(encoding='utf-8'))
    contract.update(sources=list(map(str, sources)), node_json=str(nodes), paths_json=str(roads),
                    parking_json=str(parking), vehicles_csv=str(vehicles),
                    template_root=str(template_root), template_config=str(old_config))
    bootstrap_config = root / 'day_contract.yaml'
    bootstrap_config.write_text(yaml.safe_dump(contract, allow_unicode=True), encoding='utf-8')
    settings = DayDataSettings.load(bootstrap_config)
    day_config = root / 'day.yaml'
    day_config.write_text('fixture: true\n', encoding='utf-8')
    return replace(settings, project_root=project, output_root=root / 'day_output', template_root=template_root,
                   template_config=old_config, source_paths=tuple(sources), node_json=nodes, paths_json=roads,
                   parking_json=parking, vehicles_csv=vehicles, config_path=day_config,
                   task_counts=(60,), train_counts=(1,), holdout_per_scale=1, fleet_sizes=(16, 32, 48))
