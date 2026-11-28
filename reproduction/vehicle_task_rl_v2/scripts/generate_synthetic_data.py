from pathlib import Path
from vehicle_task_rl.synthetic.settings import SyntheticSettings
from vehicle_task_rl.synthetic.generation import generate_dataset
if __name__=='__main__':
    print(generate_dataset(SyntheticSettings.load(Path('configs/synthetic_data_v1.yaml')).output_root,SyntheticSettings.load(Path('configs/synthetic_data_v1.yaml'))),flush=True)
