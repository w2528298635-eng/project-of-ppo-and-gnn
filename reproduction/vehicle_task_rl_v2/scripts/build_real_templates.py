import argparse
from pathlib import Path
from vehicle_task_rl.synthetic.settings import SyntheticSettings
from vehicle_task_rl.synthetic.sources import read_dispatches,hash_inputs
from vehicle_task_rl.synthetic.locations import build_location_index
from vehicle_task_rl.synthetic.templates import load_vehicles,build_templates
from vehicle_task_rl.synthetic.audit import audit_templates,write_template_bundle
from vehicle_task_rl.routing.road_network import RoadNetwork

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,default=Path('configs/synthetic_data_v1.yaml'));a=parser.parse_args()
    s=SyntheticSettings.load(a.config);before=hash_inputs(s.input_paths())
    frame=read_dispatches(s.source_paths);vehicles=load_vehicles(s.vehicles_csv);road=RoadNetwork.from_legacy(s.node_json,s.paths_json)
    bundle=build_templates(frame,build_location_index(s.node_json),vehicles,road,s)
    report=audit_templates(bundle,frame,vehicles,road,s);write_template_bundle(bundle,report,s.output_root)
    if before!=hash_inputs(s.input_paths()):raise RuntimeError('source hashes changed during audit')
    print(report.summary,flush=True);print('PASSED' if report.passed else 'FAILED',report.issues,flush=True)
    if not report.passed:raise SystemExit(2)

if __name__=='__main__':main()
